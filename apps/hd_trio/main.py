"""HD Trio — 3-camera interactive installation with fluid rendering."""

import logging
import time
from functools import partial

from modules.camera import CameraFrame, CameraHealth, CameraSource, CameraTracklets, frame_size
from modules.camera.oakd import Camera, ModelChain, WarpSettings
from modules.recording import ChunkTimer, ChunkTimerSettings, Player, Recorder, Track, replay
from modules.settings import SettingsStore
from modules.panel import PanelServer
from modules.inout import OscSound, OscReceiver
from modules.tracker import PerCamTracker, OcSortTracker
from modules.pose import nodes, features, analytics, pipeline, FrameDict, PoseRecorder, PoseRecorderSettings
from modules.perception import pose, segmentation, person, crop, BatchUploader, CameraSync, CropExtractor, Crops, Perception, PerceptionFrameJoin, Masks, PersonDetectorModel, PersonSegmenterModel, PoseDetectorModel, Poses
from modules.sequencer import SequencerState
from modules.window import WindowManagerSettings

from .artnet_bars import ArtNetBars
from .board import RenderBoard
from .pose.pipeline import pipeline_spec
from .settings import Settings, Stage, ShowState, IntroSequenceSettings, OakGroup
from .show_sequencer import ShowSequencer
from .sound_extras import SoundExtras
from .render import HDTrioRender

logger = logging.getLogger(__name__)

DATA_PATH = 'apps/hd_trio/data'


def connect_recorders(video_recorder: Recorder, pose_recorder: PoseRecorder) -> None:
    """The session's poses recorded with its video: into its folder, cut at its cuts, stopped at its stop."""
    video_recorder.add_start_callback(pose_recorder.start)
    video_recorder.add_cut_callback(pose_recorder.cut)
    video_recorder.add_stop_callback(pose_recorder.stop)


class HDTrioMain:
    def __init__(self, simulation: bool = False, interface: bool = True) -> None:
        self.is_running: bool = False
        self.is_finished: bool = False

        # SETTINGS
        self.settings = Settings()
        self.store = SettingsStore(f'{DATA_PATH}/settings')
        self.store.load_startup(self.settings)
        self.settings.setup.camera.sim_enabled = simulation
        if not interface:
            self.settings.setup.panel.browser = False  # launcher override; the settings file cannot turn it back on
        self.settings.initialize()
        self.panel_server = PanelServer(self.settings, self.settings.setup.panel, self.store, on_exit=self.stop)

        max_players: int = self.settings.setup.max_players
        num_cams: int = self.settings.setup.num_cams
        ps = self.settings.setup.pose

        # BLACKBOARD
        self.board = RenderBoard()

        # SESSION
        self.chunk_timer = ChunkTimer(self.settings.setup.session.control)
        self.session_osc = OscReceiver(self.settings.setup.session.osc)
        self.session_osc.bind('/start/recording', self._on_osc_start_recording)
        self.session_osc.bind('/stop/recording',  self._on_osc_stop_recording)
        self.session_osc.bind('/group/id',        self._on_osc_group_id)
        self.sequencer = ShowSequencer(self.settings.setup.session.sequencer)
        self.osc_sound = OscSound(self.settings.setup.inout.osc_sound, max_players, extras=SoundExtras(self.sequencer))
        self.sequencer.add_state_callback(self.board.set_sequencer_state)
        self.sequencer.add_state_callback(self.osc_sound.set_sequencer_state)
        self.video_recorder = Recorder(self.settings.setup.session.video, num_cams, data_path=DATA_PATH)
        self.pose_recorder = PoseRecorder(self.settings.setup.session.pose, data_path=DATA_PATH,
                                          called=lambda: self.settings.setup.session.video.enabled)
        connect_recorders(self.video_recorder, self.pose_recorder)

        # The intro figure's recorder, outside the session's shared start and stop (HD_TRIO.md, The intro figure)
        self.intro_recorder = PoseRecorder(self.settings.setup.render.intro_sequence.recorder, data_path=DATA_PATH)
        self._prev_in_record_window: bool = False
        self.sequencer.add_state_callback(self._on_show_state)
        self.settings.setup.render.intro_sequence.bind(IntroSequenceSettings.arm_record, self._on_arm_record)
        self.artnet_controllers: list[ArtNetBars] = []
        for i in range(max_players):
            self.artnet_controllers.append(ArtNetBars(self.settings.setup.inout.artnets[i]))

        # CAMERA
        self.cameras: list[CameraSource] = []
        self.player: Player | None = None
        self.person_detector: person.PersonDetector | None = None      # the PC detector, live and in playback: the last model of perception
        self.oc_sort_trackers: list[OcSortTracker] = []                     # its boxes into each camera's tracklets
        if self.settings.setup.pc.person_detector_enabled:
            self.person_detector = person.PersonDetector(PersonDetectorModel.YOLOV8N, self.settings.setup.pc.person_detector, self.settings.setup.pc.person_detector_runner)     # the OAK-D's
            self.oc_sort_trackers = [OcSortTracker(i) for i in range(num_cams)]
            for oc_sort_tracker in self.oc_sort_trackers:
                self.person_detector.add_detection_callback(oc_sort_tracker.submit_detection)
        if self.settings.setup.camera.sim_enabled:
            self.player = Player(self.settings.setup.camera.simulator, num_cams, data_path=DATA_PATH)
            if self.settings.setup.camera.replay:
                # the recordings on the host, without a device
                for i in range(num_cams):
                    self.cameras.append(replay.Camera(self.player, self.settings.setup.camera.cameras[i].readings, i))
            else:
                for i in range(num_cams):
                    cam = self.settings.setup.camera.cameras[i]
                    self.cameras.append(Camera(cam, i, clips=self.player, warp=cam.warp, model_chain=self.settings.setup.camera.model_chain,
                                               detector=self.settings.setup.camera.person_detector))
        else:
            for i in range(num_cams):
                cam = self.settings.setup.camera.cameras[i]
                self.cameras.append(Camera(cam, i, color_sensor=cam.color_sensor, warp=cam.warp, model_chain=self.settings.setup.camera.model_chain,
                                           detector=self.settings.setup.camera.person_detector))
        self.frame_sync: CameraSync[CameraFrame] = CameraSync(self.settings.setup.camera.frame_sync, 'frame_sync')
        self.uploader = BatchUploader()    # a synced set of the cameras' frames onto the GPU as one batch, on its own thread
        self.tracker = PerCamTracker(self.settings.setup.camera.tracker, num_cams, max_players=1)
        self.tracklet_sync: CameraSync[CameraTracklets] = CameraSync(self.settings.setup.camera.tracklet_sync, 'tracklet_sync')
        # PERCEPTION — each uploaded set and the tracker's players, through the crop step (the pose model's crops and the
        # segmentation's, in one pass, from the same images and boxes) to the models
        pc = self.settings.setup.pc
        self.pose_detector = pose.PoseDetector(PoseDetectorModel.RTMPOSE_L, pc.pose, pc.pose_detector_runner, max_players)
        # The segmentation's crops at the cameras' delivered rows: the largest a player can be
        rows: int = max(frame_size(cam.resolution, cam.square, cam.frame_height)[1] for cam in self.settings.setup.camera.cameras[:num_cams])
        self.segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, pc.segmentation, pc.person_segmenter_runner, max_players,
                                                     segmentation.crop_size(rows))
        self.crops = CropExtractor((pc.pose, self.pose_detector.card.width, self.pose_detector.card.height, self.pose_detector),
                                   (pc.segmentation, *self.segmenter.crop_size, self.segmenter), max_players=max_players)
        self.crops.add_set_callback(self.pose_detector.submit)
        self.perception = Perception(max_players, self.crops, self.pose_detector, self.person_detector, ps.perception)
        # the image, the crops, their masks and their poses of one moment (its render reads it: HD_TRIO_PLAN topic B)
        self.perception_frame_join = PerceptionFrameJoin(ps.perception_frame_join, (Crops, Masks, Poses))

        # The camera's thread only hands its frames and tracklets over: the frames to the frames' sync and the
        # recorder, the tracklets to the uploader, which straightens them and hands them to the tracker, the board, the tracklets' sync and the recorder. The
        # tracklets are the camera's, or with the PC detector on the OC-SORT trackers': the tracker gets one source
        for camera in self.cameras:
            camera.add_frame_callback(self.frame_sync.submit)          # the live path first, the recorder after it
            camera.add_frame_callback(self.video_recorder.submit_frame)
            camera.add_tracklet_callback(self.uploader.submit_tracklets)
        for oc_sort_tracker in self.oc_sort_trackers:
            oc_sort_tracker.add_tracklet_callback(self._on_detected_tracklets)
        # What each camera's captures wait for from the first: tracklets with the PC detector on, or with the
        # device's YOLO on, live and through the clip camera (a replay's where the recording holds them,
        # `_expect_held_tracklets`), and the poses of each image set. The tracklets go through the uploader, which straightens
        # and mirrors them as their frame; the OAK-D's warp on the device delivers them straight already
        replaying: bool = self.settings.setup.camera.sim_enabled and self.settings.setup.camera.replay
        camera_detecting: bool = self.settings.setup.camera.model_chain != ModelChain.OFF and not replaying
        for i in range(num_cams):
            self.video_recorder.expect_tracks(i, tracklets=camera_detecting or self._host_detecting(), poses=True)
        if self.player is not None and replaying and not self._host_detecting():
            self.player.add_jump_callback(partial(self._expect_held_tracklets, self.player))

        # DETECTION
        features.configure_features(max_players)

        # The tracker's players to perception; the crop step, on perception's thread, tells the poses asked per camera
        self.tracker.add_tracklet_callback(self.perception.set_tracklets)
        self.crops.add_asked_callback(self._on_asked)

        # THE SYNCS' HAND-OFFS, each on its own thread: the frames' set to the uploader, the tracklets' to the tracker
        self.frame_sync.add_set_callback(self.uploader.submit_set)
        self.uploader.add_tracklet_callback(self._on_camera_tracklets)    # straightened as the images are
        self.tracklet_sync.add_set_callback(self._on_tracklet_set)

        # THE UPLOADER'S HAND-OFFS, in order on its thread: each uploaded image to the board and the perception frame
        # sync, then the set's snapshot to perception
        self.uploader.add_finished_gpu_image_callback(self.board.set_camera_image)
        self.uploader.add_finished_gpu_image_callback(self.perception_frame_join.submit_image)
        self.uploader.add_snapshot_callback(self.perception.submit)
        # The segmentation, the board and the perception frame join read the segmentation's crops, cut from the same
        # images and boxes as the pose model's
        self.crops.add_image_callback(self.segmenter.submit, pc.segmentation)
        self.crops.add_finished_image_callback(self._on_crops, pc.segmentation)
        self.segmenter.add_segmentation_callback(self._on_masks)

        # POSE PIPELINE — the stages are declared in pose/pipeline.py. Perception's poses drive the frame domain;
        # the render tick drives the output domain (LERP). Every stage's
        # frames go to the board, the pose recorders and the sound; the board also reads each stage's window; perception's
        # pose sets go to the video recorder with their frames.
        self.similarity_hold = nodes.SimilarityResultHold()              # the threaded analytics' way back into SMOOTH
        self.pipeline = pipeline.PosePipeline(ps.pose_pipeline, pipeline_spec(ps, self.perception, self.similarity_hold))
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.board.set_frames, stage))
            self.pipeline.add_frames_callback(stage, partial(self.pose_recorder.submit_frames, stage))
            self.pipeline.add_frames_callback(stage, partial(self._submit_intro_frames, stage))
            self.pipeline.add_frames_callback(stage, partial(self.osc_sound.submit_frames, stage))
            self.board.set_window_source(stage, self.pipeline.window(stage))
        self.perception.add_pose_set_callback(self._record_poses)     # each image set's poses, with the video
        self.pipeline.add_frames_callback(Stage.RAW, lambda poses: self.perception_frame_join.submit(*Poses.by_camera(poses)))

        # The threaded analytics read the SMOOTH window and hand their result to the hold.
        self.window_similarity  = analytics.WindowSimilarity(max_players, ps.similarity.window_similarity)
        self.window_correlator = analytics.WindowCorrelation(max_players, ps.similarity.window_correlation)
        self.pipeline.window(Stage.SMOOTH).add_windows_callback(self.window_similarity.submit)
        self.window_similarity.add_similarity_callback(self.similarity_hold.set)
        self.pipeline.window(Stage.SMOOTH).add_windows_callback(self.window_correlator.submit)
        self.window_correlator.add_similarity_callback(self.similarity_hold.set)

        # CAMERA HEALTH — each camera's IMU reading against its correction and its frame rate against the settings file,
        # as one pinned badge
        self.camera_health = CameraHealth(self.settings.setup.camera.cameras, self.settings.setup.camera.camera_health)

        # RENDER
        self.render = HDTrioRender(self.board, self.settings.setup.render, self.settings.setup.render.window, self.settings.setup.camera.cameras,
                                   data_path=DATA_PATH)
        self.settings.setup.render.window.bind(WindowManagerSettings.avg_fps, self._on_render_fps)
        for camera in self.cameras:
            self.render.add_update_callback(camera.update)
        self.render.add_update_callback(self.camera_health.update)
        self.render.add_update_callback(self.sequencer.update)
        self.render.add_update_callback(self.perception_frame_join.update)
        self.render.add_update_callback(self._update_poses)
        self.render.add_exit_callback(self.stop)

    def start(self) -> None:
        self.panel_server.start()

        # The models before perception, perception before the uploader: each stage's inputs come once it runs
        if self.person_detector is not None:
            self.person_detector.start()
        self.pose_detector.start()
        self.segmenter.start()
        self.pipeline.start()
        self.perception_frame_join.start()
        self.perception.start()
        self.tracker.start()
        self.uploader.start()
        self.frame_sync.start()
        self.tracklet_sync.start()
        for camera in self.cameras:
            camera.start()
        self.settings.setup.camera.bind(OakGroup.straighten, self._on_straighten)
        self.window_similarity.start()
        self.window_correlator.start()

        self.osc_sound.start()
        self.session_osc.start()
        for artnet in self.artnet_controllers:
            artnet.start()

        if self.player:
            self.player.start()
        self.video_recorder.start()

        self.is_running = True

    def _host_detecting(self) -> bool:
        return self.person_detector is not None

    def _on_camera_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The camera's tracklets (a replay's recorded ones in -sim), straightened as the images are, on the uploader's
        thread, unless the PC detector is on."""
        if not self._host_detecting():
            self._hand_over_tracklets(cam_tracklets)

    def _on_detected_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The OC-SORT trackers' tracklets, on the detector's thread, while the PC detector is on."""
        if self._host_detecting():
            self._hand_over_tracklets(cam_tracklets)

    def _hand_over_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The tracklets to the tracker, the board, the tracklets' sync and the recorder."""
        self.tracker.submit_cam_tracklets(cam_tracklets)
        self.board.set_camera_tracklets(cam_tracklets)
        self.tracklet_sync.submit(cam_tracklets)
        self.video_recorder.submit_tracklets(cam_tracklets)

    def _on_tracklet_set(self, items: dict[int, CameraTracklets]) -> None:
        """A set of the cameras' tracklet messages, on the tracklets' sync's thread: the tracker's update, at the newest
        of their capture times."""
        self.tracker.update(max(message.timestamp for message in items.values()))

    def _on_asked(self, timestamp: float, cam_id: int, asked: FrameDict | None) -> None:
        """A set's poses for one camera, on perception's thread: the perception frame join hears whether
        poses, crops and masks come for the camera's image, so a frame without a player does not wait."""
        taken: bool = asked is not None
        self.perception_frame_join.expect(cam_id, timestamp, taken and bool(asked) and self.settings.setup.pc.segmentation.enabled)

    def _on_crops(self, poses: FrameDict, crops: crop.CropImageDict) -> None:
        """The segmentation's crops, written, on perception's thread, to the perception frame join, and to the board, which
        keeps the latest: a player whose crop is None (its image dropped) keeps its last one."""
        self.perception_frame_join.submit(*Crops.by_camera(poses, crops))
        last = self.board.get_crop_image
        self.board.set_crop_images({track_id: image if image.crop is not None else last(track_id) or image
                                    for track_id, image in crops.items()})

    def _on_masks(self, poses: FrameDict, masks: segmentation.ImageDict) -> None:
        """The segmentation's masks, on its thread, to the perception frame join, and to the board, which keeps the
        latest: a player whose mask is None (its batch dropped) keeps its last one; no players clears them."""
        self.perception_frame_join.submit(*Masks.by_camera(poses, masks))
        last = self.board.get_segmentation_image
        self.board.set_segmentation_images({track_id: image if image.mask is not None else last(track_id) or image
                                            for track_id, image in masks.items()})

    def _record_poses(self, poses: FrameDict, timestamps: dict[int, float]) -> None:
        """An image set's poses with its capture times, on the producer's thread, to the recorder as they are: their
        hand-over, stamped here; the recorder packs them on its own thread."""
        self.video_recorder.submit_poses(poses, timestamps, time.perf_counter())

    def _expect_held_tracklets(self, player: Player) -> None:
        """A recording starts to play, on the player's thread: the recorder hears whether tracklets come, which they do
        where the recording holds them."""
        for camera in self.cameras:
            self.video_recorder.expect_tracks(camera.cam_id, tracklets=Track.TRACKLETS in player.held, poses=True)

    def _update_poses(self, now: float) -> None:
        """The render tick drives the pipeline's output domain (LERP) at the frame's time."""
        self.pipeline.update(pipeline.Domain.OUTPUT, now)

    def _on_straighten(self, value=None) -> None:
        """The camera group's Straighten: each camera's pressed in turn."""
        for camera in self.settings.setup.camera.cameras:
            WarpSettings.straighten.fire(camera.warp)

    def stop(self) -> None:
        if not self.is_running:
            return
        self.is_running = False

        self.panel_server.stop()
        self.settings.setup.render.intro_sequence.unbind(IntroSequenceSettings.arm_record, self._on_arm_record)
        self.settings.setup.render.window.unbind(WindowManagerSettings.avg_fps, self._on_render_fps)
        self.sequencer.stop()

        self.render.stop()

        if self.player:
            self.player.stop()
        self.settings.setup.camera.unbind(OakGroup.straighten, self._on_straighten)
        for camera in self.cameras:
            camera.stop()
        self.frame_sync.stop()
        self.tracklet_sync.stop()
        self.uploader.stop()
        self.perception.stop()
        self.pipeline.stop()
        self.perception_frame_join.stop()
        self.chunk_timer.stop()
        self.video_recorder.stop()
        self.pose_recorder.close()        # each writes the chunk it is on and lets go of its settings
        self.intro_recorder.close()

        self.tracker.stop()
        self.osc_sound.stop()

        for artnet in self.artnet_controllers:
            artnet.stop()

        self.session_osc.stop()

        self.pose_detector.stop()
        if self.person_detector is not None:
            self.person_detector.stop()
        self.segmenter.stop()
        self.window_similarity.stop()
        self.window_correlator.stop()

        for camera in self.cameras:
            camera.join(timeout=10)

        self.is_finished = True

    def _on_arm_record(self, armed: bool) -> None:
        """Warn at arm time if the configured window can never open."""
        intro = self.settings.setup.render.intro_sequence
        if armed and intro.record_end < intro.record_start:
            logger.warning("intro record window is empty: record_end (%s) is before record_start (%s)",
                           intro.record_end.name, intro.record_start.name)

    def _submit_intro_frames(self, stage: Stage, frames: FrameDict) -> None:
        """Submit only the performer's track, so the intro file holds one figure."""
        track_id: int = self.settings.setup.render.intro_sequence.record_track
        frame = frames.get(track_id)
        self.intro_recorder.submit_frames(stage, {track_id: frame} if frame is not None else {})

    def _on_show_state(self, state: SequencerState) -> None:
        """Start and stop the intro recording on its state window, `record_start` to `record_end` in show order."""
        intro = self.settings.setup.render.intro_sequence
        show_state = ShowState(state.state)
        in_window: bool = intro.record_start <= show_state <= intro.record_end
        entering: bool = in_window and not self._prev_in_record_window
        leaving: bool = self._prev_in_record_window and not in_window
        self._prev_in_record_window = in_window

        if entering and intro.arm_record:
            PoseRecorderSettings.start.fire(intro.recorder)
        elif leaving and intro.recorder.recording:
            PoseRecorderSettings.stop.fire(intro.recorder)
            intro.arm_record = False

    def _on_osc_start_recording(self, *_) -> None:
        ChunkTimerSettings.start.fire(self.settings.setup.session)

    def _on_osc_stop_recording(self, *_) -> None:
        ChunkTimerSettings.stop.fire(self.settings.setup.session)

    def _on_osc_group_id(self, gid: str, *_) -> None:
        self.settings.setup.session.name = gid

    def _on_render_fps(self, fps: int) -> None:
        if fps > 0:
            self.settings.setup.render_fps = float(fps)
