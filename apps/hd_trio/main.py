"""HD Trio — 3-camera interactive installation with fluid rendering."""

import logging
from functools import partial

from modules.camera import COLOR_TRACK, CameraFrame, CameraHealth, CameraTrackCodec, CameraTracklets, Projection, TrackletTrackCodec, frame_size, replay
from modules.camera.oakd import Camera, ModelPipeline, WarpSettings
from modules.recording import Player, Recorder, TrackCodec, TrackHeader, TrackReplay
from modules.settings import SettingsStore
from modules.panel import PanelServer
from modules.inout import OscSound, OscReceiver
from modules.tracker import OcSortTracker
from modules.pose import nodes, features, analytics, pipeline, FrameDict
from modules.perception import CameraPoseProducer, GpuImage, person, pose, segmentation, crop, BatchUploader, BoxPredictor, CameraSync, Crop, CropStep, Crops, Perception, PerceptionFrameJoin, PerceptionHealth, Masks, \
    PersonDetectorModel, PersonSegmenterModel, PlayerSelector, PoseDetectorModel, Poses, PoseTrackCodec, player_gates
from modules.utils import PerformanceTimer

from .artnet_bars import ArtNetBars
from .board import RenderBoard
from .pose.pipeline import pipeline_spec
from .session import Session
from .settings import Settings, Stage, OakGroup, PerceptionGroup, PerceptionSource
from .hd_trio_sequencer import HdTrioSequencer
from .intro import Intro
from .sound_extras import SoundExtras
from .render import HdTrioRender
from .series import Series, TIMER_SERIES

logger = logging.getLogger(__name__)

DATA_PATH = 'apps/hd_trio/data'
PROJECTION: Projection = Projection.PERSPECTIVE     # each camera's straight image
SQUARE: bool = True                                 # each camera's frame square, with the detector made for it
CAM_PLAYERS: int = 1                                # the players one camera holds
POSE_MODEL: PoseDetectorModel = PoseDetectorModel.RTMPOSE_L


class HDTrioMain:
    def __init__(self, simulation: bool = False, interface: bool = True) -> None:
        self.is_running: bool = False
        self.is_finished: bool = False

        # SETTINGS
        self.settings = Settings()
        self.store = SettingsStore(f'{DATA_PATH}/settings')
        self.store.load_default_file(self.settings)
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

        # RECORDERS — what the app records: the camera's color, the PC's tracklets, the poses and the masks. -sim plays
        # the camera's color, which the PC's perception runs on as live (its readings not yet, as the converted -sim
        # recordings hold none: CAMERA_PLAN.md, the recording format changes), or with `perception.source` RECORDING
        # every track, whose tracklets, poses and masks take the perception's place
        pc = self.settings.setup.perception
        self.recorded: bool = self.settings.setup.camera.sim_enabled and pc.source == PerceptionSource.RECORDING
        image_sizes: list[tuple[int, int]] = [frame_size(cam.sensor.resolution, SQUARE, cam.reprojection.frame_height)
                                              for cam in self.settings.setup.camera.cameras[:num_cams]]
        mask_size: tuple[int, int] = segmentation.crop_size(max(height for _, height in image_sizes))   # the largest a player can be
        self.camera_codec = CameraTrackCodec(depth=False)
        self.tracklet_codec = TrackletTrackCodec(players=True)
        self.pose_codec = PoseTrackCodec()
        self.masks_codec = segmentation.SegmentationMasksTrackCodec(CAM_PLAYERS, mask_size, image_sizes)
        codecs: list[TrackCodec] = [self.camera_codec, self.tracklet_codec, self.pose_codec, self.masks_codec]
        played: list[TrackHeader] = ([h for codec in codecs for h in codec.headers] if self.recorded else
                                     [h for h in self.camera_codec.headers if h.name == COLOR_TRACK])
        self.video_recorder = Recorder(self.settings.setup.sequencer.session.video, num_cams, codecs, data_path=DATA_PATH)

        # CAMERA
        self.cameras: list[Camera | replay.Camera] = []
        self.player: Player | None = None
        if self.settings.setup.camera.sim_enabled:
            self.player = Player(self.settings.setup.camera.simulator, num_cams, played, data_path=DATA_PATH)
            if self.settings.setup.camera.replay:
                # the recordings on the host, without a device
                for i in range(num_cams):
                    cam = self.settings.setup.camera.cameras[i]
                    self.cameras.append(replay.Camera(self.player, self.camera_codec, self.tracklet_codec if self.recorded else None, cam,
                                                      cam.sensor, cam.imu, cam_id=i, requested_fps=cam.requested_fps))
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
        # model's and the segmentation's, in one pass, from the same images and boxes) for the models. With the recording
        # as its source none is made: each camera's recorded poses and masks are played instead
        input_fps: float = self.settings.setup.input_fps     # the cameras' rate: each model's readout is judged against it
        self.perception_frame_join = PerceptionFrameJoin(pc.perception_frame_join, (Masks, Poses) if self.recorded else (Crops, Masks, Poses),
                                                         num_cams, input_fps)
        self.person_detector: person.PersonDetector | None = None
        self.player_selector: PlayerSelector | None = None
        self.pose_detector: pose.PoseDetector | None = None
        self.segmenter: segmentation.PersonSegmenter | None = None
        self.perception: Perception | None = None
        self.pose_producer: CameraPoseProducer | None = None
        self.track_replays: list[TrackReplay] = []
        self.pose_source: pipeline.FrameSource
        if self.recorded:
            assert self.player is not None      # the recording is the simulator's
            self.pose_source = self.pose_producer = CameraPoseProducer(max_players)
            for i in range(num_cams):
                pose_replay = TrackReplay(self.player, self.pose_codec, i, 'Poses')
                pose_replay.add_callback(self.pose_producer.submit)
                masks_replay = TrackReplay(self.player, self.masks_codec, i, 'Masks')
                masks_replay.add_callback(self._on_recorded_masks)
                self.track_replays += [pose_replay, masks_replay]
            for camera in self.cameras:
                camera.add_tracklet_callback(self.board.set_camera_tracklets)       # for the perception monitor
                camera.add_tracklet_callback(partial(self.video_recorder.submit, self.tracklet_codec))
        else:
            self._make_perception(pc, num_cams, max_players, mask_size, input_fps)
            assert self.perception is not None
            self.pose_source = self.perception

        # The camera's thread only hands its frames over: to the frames' sync and the recorder
        for camera in self.cameras:
            camera.add_frame_callback(self.frame_sync.submit)          # the live path first, the recorder after it
            camera.add_frame_callback(partial(self.video_recorder.submit, self.camera_codec))

        # THE FRAMES' SYNC hands its set to the uploader, on its own thread; the uploader's hand-offs, in order on its
        # thread: each uploaded image to the perception frame join, then (in `_make_perception`) the set's snapshot
        self.frame_sync.add_set_callback(self.uploader.submit_set)
        self.uploader.add_finished_gpu_image_callback(self.perception_frame_join.submit_image)
        self.uploader.add_finished_gpu_image_callback(self._on_image)
        if self.perception is not None:
            self.uploader.add_snapshot_callback(self.perception.submit)
        # The join's frames, each camera's image with its crops, masks and poses of one capture, to the render's board
        self.perception_frame_join.add_frame_callback(self.board.set_perception_frame)
        self.perception_frame_join.add_latency_callback(partial(self.board.set_time_sample, Series.CAPTURE_LATENCY))

        # POSE PIPELINE — the stages are declared in pose/pipeline.py. Perception's poses drive the frame domain;
        # the render tick drives the output domain (LERP). Every stage's frames go to the board and the session's pose
        # recorder; the board also reads each stage's window; perception's pose sets go to the video recorder with their
        # frames.
        features.configure_features(max_players)
        self.similarity_hold = nodes.SimilarityResultHold()              # the threaded analytics' way back into SMOOTH
        self.pipeline = pipeline.PosePipeline(ps.pose_pipeline, pipeline_spec(ps, self.pose_source, POSE_MODEL.card.aspect_ratio,
                                                                                   self.similarity_hold))
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.board.set_frames, stage))
            self.board.set_window_source(stage, self.pipeline.window(stage))
        self.pipeline.add_latency_callback(Stage.RAW, partial(self.board.set_time_sample, Series.POSE_LATENCY_RAW))
        self.pipeline.add_latency_callback(Stage.SMOOTH, partial(self.board.set_time_sample, Series.POSE_LATENCY_SMOOTH))
        pose_sets: Perception | CameraPoseProducer | None = self.perception if self.perception is not None else self.pose_producer
        assert pose_sets is not None
        pose_sets.add_pose_set_callback(self._record_poses)     # each image set's poses, with the video
        pose_sets.add_pose_set_callback(self._on_pose_set)

        # The window correlation, on its own thread, reads the SMOOTH window and hands its result to the hold.
        self.window_correlation = analytics.WindowCorrelation(max_players, ps.smooth.window_correlation)
        self.pipeline.window(Stage.SMOOTH).add_windows_callback(self.window_correlation.submit)
        self.window_correlation.add_similarity_callback(self.similarity_hold.set)

        # SEQUENCER — the sequencer plays the states, ticked by the render, to the board and to the intro figure, which
        # plays a camera's poses of a session recording through the pose stages again (HD_TRIO.md, The intro figure)
        seq = self.settings.setup.sequencer
        self.sequencer = HdTrioSequencer(seq.states)
        self.sequencer.add_state_callback(self.board.set_sequencer_state)
        self.intro = Intro(seq.intro, ps, num_cams, max_players, POSE_MODEL.card.aspect_ratio, DATA_PATH)
        self.sequencer.add_state_callback(self.intro.set_sequencer_state)

        # SESSION — one run of the sequencer, recorded or not: its card, OSC's commands and the sequencer's end start and end it
        self.session = Session(self.settings.setup.sequencer.session, self.sequencer, self.video_recorder)
        self.session_osc = OscReceiver(self.settings.setup.sequencer.session.osc)
        self.session_osc.bind('/start/recording', self._on_osc_start_recording)
        self.session_osc.bind('/stop/recording',  self._on_osc_stop_recording)
        self.session_osc.bind('/group/id',        self._on_osc_group_id)

        # CAMERA HEALTH — the worst camera's verdict, as one pinned light
        self.camera_health = CameraHealth(self.cameras, self.settings.setup.camera.camera_health)
        # PERCEPTION HEALTH — the worst stream's verdict, as one pinned light
        self.perception_health = PerceptionHealth([*(model.meters for model in self._models()), self.perception_frame_join.meters],
                                                  pc.perception_health)

        # RENDER
        self.render = HdTrioRender(self.board, self.settings.setup.render, self.settings.setup.render.viewports, self.settings.setup.flow, self.intro,
                                   self.settings.setup.render.window, num_cams, max_players, self.cameras, lambda: player_gates(pc.player_selector),
                                   partial(self.pipeline.pose_at, Stage.LERP))
        for camera in self.cameras:
            self.render.add_update_callback(camera.update)
        self.render.add_update_callback(self.camera_health.update)
        self.render.add_update_callback(self.sequencer.update)
        self.render.add_update_callback(self.intro.update)
        for model in self._models():
            self.render.add_update_callback(model.update)
        self.render.add_update_callback(self.perception_frame_join.update)
        self.render.add_update_callback(self.perception_health.update)     # after the readouts it reads
        self.render.add_update_callback(self._update_poses)
        self.render.add_exit_callback(self.stop)

        # Every loop of a recording starts the flow from rest, so two runs of one clip compare
        if self.player:
            self.player.add_loop_callback(self.render.reset_flow)

        # INOUT — last, as it only receives: the pose stages and the sequencer to the OSC sound to Max; the Art-Net bars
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
        for model in self._models():
            model.start()
        self.pipeline.start()
        self.perception_frame_join.start()
        if self.perception is not None:
            self.perception.start()
        if self.player_selector is not None:
            self.player_selector.start()
        if self.pose_producer is not None:
            self.pose_producer.start()
        for track_replay in self.track_replays:
            track_replay.start()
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
        self.intro.start()
        self.video_recorder.start()

        self.is_running = True
        # last: the models load beside the cameras; one that cannot load raises, and the launcher stops the app
        for model in self._models():
            model.wait_ready()

    def _make_perception(self, pc: PerceptionGroup, num_cams: int, max_players: int, mask_size: tuple[int, int],
                         input_fps: float) -> None:
        """The PC's perception: the person detector, a tracker per camera, the player selector, the crop step, the pose
        model and RVM, wired to the uploader, the board and the recorder."""
        person_detector = self.person_detector = person.PersonDetector(PersonDetectorModel.YOLO26N, pc.person_detector, num_cams, input_fps)
        for i in range(num_cams):
            oc_sort_tracker = OcSortTracker(i)
            person_detector.add_detection_callback(oc_sort_tracker.submit_detection)
            oc_sort_tracker.add_tracklet_callback(self.uploader.submit_tracklets)
        player_selector = self.player_selector = PlayerSelector(pc.player_selector, num_cams, max_players=CAM_PLAYERS)
        pose_detector = self.pose_detector = pose.PoseDetector(POSE_MODEL, pc.pose_detector, max_players, num_cams, input_fps)
        # The segmentation's crops at the cameras' delivered rows: the largest a player can be
        pose_crop = Crop(pc.pose_detector, pose_detector.card.width, pose_detector.card.height, pose_detector)
        segmenter = self.segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, pc.person_segmenter, max_players,
                                                                 mask_size, num_cams, input_fps)
        crops = CropStep(pose_crop, Crop(pc.person_segmenter, *segmenter.crop_size, segmenter), max_players=max_players)
        crops.add_set_callback(pose_detector.submit)
        pose_detector.add_pose_set_callback(crops.set_last_poses)     # a lost player is cut around its last pose
        perception = self.perception = Perception(max_players, crops, pose_detector, person_detector, BoxPredictor(pc.box_predictor))

        # The player selector's players to perception and the board (the perception monitor)
        player_selector.add_tracklet_callback(perception.set_tracklets)
        player_selector.add_tracklet_callback(self.board.set_tracklets)
        # The OC-SORT trackers' tracklets come back through the uploader, straightened as the images are, to the player
        # selector and the board; each camera message as the player selector hands it on, its tracklets named with their
        # player and the camera's players, to the recorder: the camera's truth, as a camera that picks its players records it
        self.uploader.add_tracklet_callback(self._on_camera_tracklets)
        player_selector.add_cam_tracklets_callback(partial(self.video_recorder.submit, self.tracklet_codec))
        # The segmentation and the perception frame join read the segmentation's crops, cut from the same images and
        # boxes as the pose model's; every set, so each answers every image
        crops.add_set_callback(segmenter.submit, pc.person_segmenter)
        crops.add_finished_set_callback(self._on_crops, pc.person_segmenter)
        segmenter.add_segmentation_callback(self._on_masks)

    def _models(self) -> list[person.PersonDetector | pose.PoseDetector | segmentation.PersonSegmenter]:
        """The models made: none with the recording as the perception's source."""
        return [model for model in (self.person_detector, self.pose_detector, self.segmenter) if model is not None]

    def _on_camera_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's OC-SORT tracklets, straightened as the images are, on the uploader's thread, to the player selector, which
        updates at their capture time once they have reached its queue, and the board."""
        assert self.player_selector is not None     # the trackers are made with it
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
        """The segmentation's masks, on its thread, to the perception frame join and the recorder, one result a camera."""
        results: list[Masks] = Masks.by_camera(poses, masks, timestamps)
        self.perception_frame_join.submit(*results)
        for result in results:
            self.video_recorder.submit(self.masks_codec, result)

    def _on_recorded_masks(self, masks: Masks) -> None:
        """A camera's recorded masks, on its replay's thread, to the perception frame join and the recorder, as the
        segmentation's."""
        self.perception_frame_join.submit(masks)
        self.video_recorder.submit(self.masks_codec, masks)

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
        self.session.close()
        self.sequencer.stop()

        self.render.stop()

        if self.player:
            self.player.stop()
        self.intro.stop()
        self.settings.setup.camera.unbind(OakGroup.straighten, self._on_straighten)
        for camera in self.cameras:
            camera.stop()
        for track_replay in self.track_replays:
            track_replay.stop()
        self.frame_sync.stop()
        self.uploader.stop()
        if self.perception is not None:
            self.perception.stop()
        if self.pose_producer is not None:
            self.pose_producer.stop()
        self.pipeline.stop()
        self.perception_frame_join.stop()
        self.video_recorder.stop()

        if self.player_selector is not None:
            self.player_selector.stop()
        self.osc_sound.stop()

        for artnet in self.artnet_controllers:
            artnet.stop()

        self.session_osc.stop()

        for model in self._models():
            model.stop()
        self.window_correlation.stop()

        for camera in self.cameras:
            camera.join(timeout=10)
        for track_replay in self.track_replays:
            track_replay.join(timeout=10)

        self.is_finished = True

    def _on_osc_start_recording(self, *_) -> None:
        self.session.start()

    def _on_osc_stop_recording(self, *_) -> None:
        self.session.end()

    def _on_osc_group_id(self, gid: str, *_) -> None:
        self.settings.setup.sequencer.session.name = gid

