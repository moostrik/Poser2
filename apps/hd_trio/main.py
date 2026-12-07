"""HD Trio — 3-camera interactive installation with fluid rendering."""

import logging
from functools import partial

from modules.camera import CameraFrame, CameraHealth, CameraTrackCodec, CameraTracklets, Projection, TrackletTrackCodec, frame_size, replay
from modules.camera.oakd import Camera, ModelPipeline, WarpSettings
from modules.recording import Player, Recorder, TrackCodec, TrackHeader
from modules.settings import SettingsStore
from modules.panel import PanelServer
from modules.inout import OscSound, OscReceiver
from modules.tracker import OcSortTracker
from modules.pose import nodes, features, analytics, pipeline, FrameDict, PoseRecorder, PoseRecorderSettings
from modules.perception import GpuImage, person, pose, segmentation, crop, BatchUploader, BoxPredictor, CameraSync, Crop, CropStep, Crops, Perception, PerceptionFrameJoin, PerceptionHealth, Masks, \
    PersonDetectorModel, PersonSegmenterModel, PlayerSelector, PoseDetectorModel, Poses, PoseTrackCodec, player_gates
from modules.sequencer import SequencerState
from modules.utils import PerformanceTimer

from .artnet_bars import ArtNetBars
from .board import RenderBoard
from .pose.pipeline import pipeline_spec
from .settings import Settings, Stage, ShowState, IntroSequenceSettings, OakGroup, SessionGroup
from .show_sequencer import ShowSequencer
from .sound_extras import SoundExtras
from .render import HDTrioRender
from .series import Series, TIMER_SERIES

logger = logging.getLogger(__name__)

DATA_PATH = 'apps/hd_trio/data'
PROJECTION: Projection = Projection.PERSPECTIVE     # each camera's straight image
SQUARE: bool = True                                 # each camera's frame square, with the detector made for it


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
        self.store.load_default_files(self.settings)
        self.settings.setup.camera.sim_enabled = simulation
        if not interface:
            self.settings.setup.panel.browser = False  # launcher override; the settings file cannot turn it back on
        self.settings.initialize()
        self.panel_server = PanelServer(self.settings, self.settings.setup.panel, self.store, 'HD Trio', on_exit=self.stop)

        max_players: int = self.settings.setup.max_players
        num_cams: int = self.settings.setup.num_cams
        ps = self.settings.setup.pose

        # BLACKBOARD
        self.board = RenderBoard()

        # SESSION — the user's commands by OSC; its start and stop start and stop the show too (settings.py)
        self.session_osc = OscReceiver(self.settings.setup.session.osc)
        self.session_osc.bind('/start/recording', self._on_osc_start_recording)
        self.session_osc.bind('/stop/recording',  self._on_osc_stop_recording)
        self.session_osc.bind('/group/id',        self._on_osc_group_id)
        # What the app records: the camera's color, the PC's tracklets and the poses; it plays the color, which the
        # PC's perception finds the players in again
        self.camera_codec = CameraTrackCodec(depth=False)
        self.tracklet_codec = TrackletTrackCodec(players=True)
        self.pose_codec = PoseTrackCodec()
        codecs: list[TrackCodec] = [self.camera_codec, self.tracklet_codec, self.pose_codec]
        played: list[TrackHeader] = [*self.camera_codec.headers]
        self.video_recorder = Recorder(self.settings.setup.session.video, num_cams, codecs, data_path=DATA_PATH,
                                      chunks=self.settings.setup.session.video.chunks)
        self.pose_recorder = PoseRecorder(self.settings.setup.session.pose, data_path=DATA_PATH,
                                          called=lambda: self.settings.setup.session.video.enabled)
        connect_recorders(self.video_recorder, self.pose_recorder)

        # CAMERA
        self.cameras: list[Camera | replay.Camera] = []
        self.player: Player | None = None
        if self.settings.setup.camera.sim_enabled:
            self.player = Player(self.settings.setup.camera.simulator, num_cams, played, data_path=DATA_PATH)
            if self.settings.setup.camera.replay:
                # the recordings on the host, without a device
                for i in range(num_cams):
                    cam = self.settings.setup.camera.cameras[i]
                    self.cameras.append(replay.Camera(self.player, self.camera_codec, None, cam, cam.sensor, cam.imu, cam_id=i, requested_fps=cam.requested_fps))
            else:
                for i in range(num_cams):
                    cam = self.settings.setup.camera.cameras[i]
                    self.cameras.append(Camera(cam, i, clips=self.player, device=cam.device, imu=cam.imu, sensor=cam.sensor, ir_lights=cam.ir_lights,
                                               reprojection=cam.reprojection, projection=PROJECTION, square=SQUARE, warp=cam.warp,
                                               model_pipeline=ModelPipeline.OFF))
        else:
            for i in range(num_cams):
                cam = self.settings.setup.camera.cameras[i]
                self.cameras.append(Camera(cam, i, device=cam.device, imu=cam.imu, sensor=cam.sensor, ir_lights=cam.ir_lights,
                                           reprojection=cam.reprojection, projection=PROJECTION, square=SQUARE, warp=cam.warp,
                                           model_pipeline=ModelPipeline.OFF))
        self.frame_sync: CameraSync[CameraFrame] = CameraSync(self.settings.setup.camera.frame_sync, 'frame_sync')
        self.uploader = BatchUploader()    # a synced set of the cameras' frames onto the GPU as one batch, on its own thread
        # PERCEPTION, on the PC — the person detector finds the people in each uploaded image, an OC-SORT tracker per
        # camera tracks them, the player selector picks one player a camera; the crop step cuts each player's crops (the pose
        # model's and the segmentation's, in one pass, from the same images and boxes) for the models
        pc = self.settings.setup.perception
        input_fps: float = self.settings.setup.input_fps     # the cameras' rate: each model's readout is judged against it
        self.person_detector = person.PersonDetector(PersonDetectorModel.YOLO26N, pc.person_detector, num_cams, input_fps)
        for i in range(num_cams):
            oc_sort_tracker = OcSortTracker(i)
            self.person_detector.add_detection_callback(oc_sort_tracker.submit_detection)
            oc_sort_tracker.add_tracklet_callback(self.uploader.submit_tracklets)
        self.player_selector = PlayerSelector(pc.player_selector, num_cams, max_players=1)
        self.pose_detector = pose.PoseDetector(PoseDetectorModel.RTMPOSE_L, pc.pose_detector, max_players, num_cams, input_fps)
        # The segmentation's crops at the cameras' delivered rows: the largest a player can be
        rows: int = max(frame_size(cam.sensor.resolution, SQUARE, cam.reprojection.frame_height)[1] for cam in self.settings.setup.camera.cameras[:num_cams])
        self.segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, pc.person_segmenter, max_players,
                                                     segmentation.crop_size(rows), num_cams, input_fps)
        self.crops = CropStep(Crop(pc.pose_detector, self.pose_detector.card.width, self.pose_detector.card.height, self.pose_detector),
                              Crop(pc.person_segmenter, *self.segmenter.crop_size, self.segmenter), max_players=max_players)
        self.crops.add_set_callback(self.pose_detector.submit)
        self.pose_detector.add_pose_set_callback(self.crops.set_last_poses)     # a lost player is cut around its last pose
        self.perception = Perception(max_players, self.crops, self.pose_detector, self.person_detector, BoxPredictor(pc.box_predictor))
        # the image, the crops, their masks and their poses of one moment, which the render reads
        self.perception_frame_join = PerceptionFrameJoin(pc.perception_frame_join, (Crops, Masks, Poses), num_cams, input_fps)

        # The camera's thread only hands its frames over: to the frames' sync and the recorder
        for camera in self.cameras:
            camera.add_frame_callback(self.frame_sync.submit)          # the live path first, the recorder after it
            camera.add_frame_callback(partial(self.video_recorder.submit, self.camera_codec))

        # The player selector's players to perception
        self.player_selector.add_tracklet_callback(self.perception.set_tracklets)
        self.player_selector.add_tracklet_callback(self.board.set_tracklets)        # for the perception monitor

        # THE FRAMES' SYNC hands its set to the uploader, on its own thread; the OC-SORT trackers' tracklets come back
        # through the uploader, straightened as the images are, to the player selector and the board
        self.frame_sync.add_set_callback(self.uploader.submit_set)
        self.uploader.add_tracklet_callback(self._on_camera_tracklets)
        # Each camera message as the player selector hands it on, its tracklets named with their player and the camera's
        # players, to the recorder: the camera's truth, as a camera that picks its players records it
        self.player_selector.add_cam_tracklets_callback(partial(self.video_recorder.submit, self.tracklet_codec))

        # THE UPLOADER'S HAND-OFFS, in order on its thread: each uploaded image to the perception frame join, then the
        # set's snapshot to perception
        self.uploader.add_finished_gpu_image_callback(self.perception_frame_join.submit_image)
        self.uploader.add_finished_gpu_image_callback(self._on_image)
        self.uploader.add_snapshot_callback(self.perception.submit)
        # The segmentation and the perception frame join read the segmentation's crops, cut from the same images and
        # boxes as the pose model's; every set, so each answers every image
        self.crops.add_set_callback(self.segmenter.submit, pc.person_segmenter)
        self.crops.add_finished_set_callback(self._on_crops, pc.person_segmenter)
        self.segmenter.add_segmentation_callback(self._on_masks)
        # The join's frames, each camera's image with its crops, masks and poses of one capture, to the render's board
        self.perception_frame_join.add_frame_callback(self.board.set_perception_frame)
        self.perception_frame_join.add_latency_callback(partial(self.board.set_time_sample, Series.CAPTURE_LATENCY))

        # POSE PIPELINE — the stages are declared in pose/pipeline.py. Perception's poses drive the frame domain;
        # the render tick drives the output domain (LERP). Every stage's frames go to the board and the session's pose
        # recorder; the board also reads each stage's window; perception's pose sets go to the video recorder with their
        # frames.
        features.configure_features(max_players)
        self.similarity_hold = nodes.SimilarityResultHold()              # the threaded analytics' way back into SMOOTH
        self.pipeline = pipeline.PosePipeline(ps.pose_pipeline, pipeline_spec(ps, self.perception, self.pose_detector.card.aspect_ratio,
                                                                                   self.similarity_hold))
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.board.set_frames, stage))
            self.pipeline.add_frames_callback(stage, partial(self.pose_recorder.submit_frames, stage))
            self.board.set_window_source(stage, self.pipeline.window(stage))
        self.pipeline.add_latency_callback(Stage.RAW, partial(self.board.set_time_sample, Series.POSE_LATENCY_RAW))
        self.pipeline.add_latency_callback(Stage.SMOOTH, partial(self.board.set_time_sample, Series.POSE_LATENCY_SMOOTH))
        self.perception.add_pose_set_callback(self._record_poses)     # each image set's poses, with the video
        self.perception.add_pose_set_callback(self._on_pose_set)

        # The window correlation, on its own thread, reads the SMOOTH window and hands its result to the hold.
        self.window_correlation = analytics.WindowCorrelation(max_players, ps.smooth.window_correlation)
        self.pipeline.window(Stage.SMOOTH).add_windows_callback(self.window_correlation.submit)
        self.window_correlation.add_similarity_callback(self.similarity_hold.set)

        # SHOW — the sequencer plays the states, ticked by the render, to the board; the intro figure's recorder records
        # each stage's performer in its state window, outside the session's shared start and stop (HD_TRIO.md, The
        # intro figure)
        show = self.settings.setup.show
        self.sequencer = ShowSequencer(show.sequencer)
        self.sequencer.add_state_callback(self.board.set_sequencer_state)
        self.sequencer.add_end_callback(self.video_recorder.end_recording)     # the session's recording ends with the show; the poses' follow
        self.intro_recorder = PoseRecorder(show.intro_sequence.recorder, data_path=DATA_PATH)
        self._prev_in_record_window: bool = False
        self.sequencer.add_state_callback(self._on_show_state)
        show.intro_sequence.bind(IntroSequenceSettings.arm_record, self._on_arm_record)
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self._submit_intro_frames, stage))

        # CAMERA HEALTH — the worst camera's verdict, as one pinned light
        self.camera_health = CameraHealth(self.cameras, self.settings.setup.camera.camera_health)
        # PERCEPTION HEALTH — the worst stream's verdict, as one pinned light
        self.perception_health = PerceptionHealth([self.person_detector.meters, self.pose_detector.meters, self.segmenter.meters,
                                                   self.perception_frame_join.meters], pc.perception_health)

        # RENDER
        self.render = HDTrioRender(self.board, self.settings.setup.render, self.settings.setup.flow, show.intro_sequence,
                                   self.settings.setup.render.window, num_cams, max_players, self.cameras, lambda: player_gates(pc.player_selector),
                                   data_path=DATA_PATH)
        for camera in self.cameras:
            self.render.add_update_callback(camera.update)
        self.render.add_update_callback(self.camera_health.update)
        self.render.add_update_callback(self.sequencer.update)
        self.render.add_update_callback(self.person_detector.update)
        self.render.add_update_callback(self.pose_detector.update)
        self.render.add_update_callback(self.segmenter.update)
        self.render.add_update_callback(self.perception_frame_join.update)
        self.render.add_update_callback(self.perception_health.update)     # after the readouts it reads
        self.render.add_update_callback(self._update_poses)
        self.render.add_exit_callback(self.stop)

        # Every loop of a recording starts the flow from rest, so two runs of one clip compare
        if self.player:
            self.player.add_loop_callback(self.render.reset_flow)

        # INOUT — last, as it only receives: the pose stages and the show to the OSC sound to Max; the Art-Net bars
        self.osc_sound = OscSound(self.settings.setup.inout.osc_sound, max_players, extras=SoundExtras(self.sequencer))
        self.sequencer.add_state_callback(self.osc_sound.set_sequencer_state)
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.osc_sound.submit_frames, stage))
        self.artnet_controllers: list[ArtNetBars] = []
        for i in range(max_players):
            self.artnet_controllers.append(ArtNetBars(self.settings.setup.inout.artnets[i]))

        # TIME SERIES — the timings the time series layer plots
        self._last_camera_frame: dict[int, float] = {}
        PerformanceTimer.add_sample_callback(self._on_timer_sample)

    def start(self) -> None:
        self.panel_server.start()

        # The models before perception, perception before the uploader: each stage's inputs come once it runs
        self.person_detector.start()
        self.pose_detector.start()
        self.segmenter.start()
        self.pipeline.start()
        self.perception_frame_join.start()
        self.perception.start()
        self.player_selector.start()
        self.uploader.start()
        self.frame_sync.start()
        for camera in self.cameras:
            camera.start()
        self.settings.setup.camera.bind(OakGroup.straighten, self._on_straighten)
        self.window_correlation.start()

        self.osc_sound.start()
        self.session_osc.start()
        for artnet in self.artnet_controllers:
            artnet.start()

        if self.player:
            self.player.start()
        self.video_recorder.start()

        self.is_running = True
        # last: the models load beside the cameras; one that cannot load raises, and the launcher stops the app
        self.person_detector.wait_ready()
        self.pose_detector.wait_ready()
        self.segmenter.wait_ready()

    def _on_camera_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's OC-SORT tracklets, straightened as the images are, on the uploader's thread, to the player selector, which
        updates at their capture time once they have reached its queue, and the board."""
        self.player_selector.submit_cam_tracklets(cam_tracklets)
        self.player_selector.update(cam_tracklets.timestamp)
        self.board.set_camera_tracklets(cam_tracklets)

    def _on_image(self, image: GpuImage) -> None:
        """An uploaded image, on the uploader's thread: the camera's interval."""
        last: float | None = self._last_camera_frame.get(image.cam_id)
        self._last_camera_frame[image.cam_id] = image.timestamp
        if last is not None:
            self.board.set_time_sample(Series.CAMERA_INTERVAL, (image.timestamp - last) * 1000.0, image.timestamp)

    def _on_timer_sample(self, name: str, time_ms: float, timestamp: float) -> None:
        series: Series | None = TIMER_SERIES.get(name)
        if series is not None:
            self.board.set_time_sample(series, time_ms, timestamp)

    def _on_pose_set(self, poses: FrameDict | None, timestamps: dict[int, float]) -> None:
        """Each image set's poses, on the pose model's thread, to the perception frame join, one result a camera."""
        self.perception_frame_join.submit(*Poses.by_camera(poses, timestamps))

    def _on_crops(self, poses: FrameDict | None, crops: crop.CropImageDict, timestamps: dict[int, float]) -> None:
        """The segmentation's crops, written, on perception's thread, to the perception frame join, one result a camera."""
        self.perception_frame_join.submit(*Crops.by_camera(poses, crops, timestamps))

    def _on_masks(self, poses: FrameDict | None, masks: segmentation.ImageDict, timestamps: dict[int, float]) -> None:
        """The segmentation's masks, on its thread, to the perception frame join, one result a camera."""
        self.perception_frame_join.submit(*Masks.by_camera(poses, masks, timestamps))

    def _record_poses(self, poses: FrameDict | None, timestamps: dict[int, float]) -> None:
        """An image set's poses with its capture times, on the producer's thread, to the recorder as they are; it packs
        them on its own thread. A set not run has none."""
        self.video_recorder.submit(self.pose_codec, (poses, timestamps))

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

        PerformanceTimer.remove_sample_callback(self._on_timer_sample)
        self.panel_server.stop()
        self.settings.setup.show.intro_sequence.unbind(IntroSequenceSettings.arm_record, self._on_arm_record)
        self.sequencer.stop()

        self.render.stop()

        if self.player:
            self.player.stop()
        self.settings.setup.camera.unbind(OakGroup.straighten, self._on_straighten)
        for camera in self.cameras:
            camera.stop()
        self.frame_sync.stop()
        self.uploader.stop()
        self.perception.stop()
        self.pipeline.stop()
        self.perception_frame_join.stop()
        self.video_recorder.stop()
        self.pose_recorder.close()        # each writes the chunk it is on and lets go of its settings
        self.intro_recorder.close()

        self.player_selector.stop()
        self.osc_sound.stop()

        for artnet in self.artnet_controllers:
            artnet.stop()

        self.session_osc.stop()

        self.pose_detector.stop()
        self.segmenter.stop()
        self.person_detector.stop()
        self.window_correlation.stop()

        for camera in self.cameras:
            camera.join(timeout=10)

        self.is_finished = True

    def _on_arm_record(self, armed: bool) -> None:
        """Warn at arm time if the configured window can never open."""
        intro = self.settings.setup.show.intro_sequence
        if armed and intro.record_end < intro.record_start:
            logger.warning("intro record window is empty: record_end (%s) is before record_start (%s)",
                           intro.record_end.name, intro.record_start.name)

    def _submit_intro_frames(self, stage: Stage, frames: FrameDict) -> None:
        """Submit only the performer's track, so the intro file holds one figure."""
        track_id: int = self.settings.setup.show.intro_sequence.record_track
        frame = frames.get(track_id)
        self.intro_recorder.submit_frames(stage, {track_id: frame} if frame is not None else {})

    def _on_show_state(self, state: SequencerState) -> None:
        """Start and stop the intro recording on its state window, `record_start` to `record_end` in show order."""
        intro = self.settings.setup.show.intro_sequence
        show_state = ShowState(state.state)
        in_window: bool = intro.record_start <= show_state <= intro.record_end
        entering: bool = in_window and not self._prev_in_record_window
        leaving: bool = self._prev_in_record_window and not in_window
        self._prev_in_record_window = in_window

        if entering and intro.arm_record:
            PoseRecorderSettings.start.fire(intro.recorder)
        elif leaving and self.intro_recorder.recording:
            PoseRecorderSettings.stop.fire(intro.recorder)
            intro.arm_record = False

    def _on_osc_start_recording(self, *_) -> None:
        SessionGroup.start.fire(self.settings.setup.session)

    def _on_osc_stop_recording(self, *_) -> None:
        SessionGroup.stop.fire(self.settings.setup.session)

    def _on_osc_group_id(self, gid: str, *_) -> None:
        self.settings.setup.session.name = gid

