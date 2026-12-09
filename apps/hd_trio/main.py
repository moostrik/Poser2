"""HD Trio — 3-camera interactive installation with fluid rendering."""

from argparse import ArgumentParser
from functools import partial

from modules.camera import CameraFrame, CameraHealth, CameraTrackCodec, Projection, TrackletTrackCodec, frame_size, replay
from modules.camera.oakd import Camera, ModelPipeline, WarpSettings
from modules.recording import Player, Recorder, TrackCodec, TrackHeader
from modules.settings import SettingsStore
from modules.panel import PanelServer
from modules.inout import OscSound, OscReceiver
from modules.pose import nodes, features, analytics, pipeline, FrameDict
from modules.perception import segmentation, BatchUploader, CameraSync, PerceptionFrameJoin, PerceptionHealth, PoseDetectorModel, \
    Poses, PoseTrackCodec, player_gates
from modules.utils import PerformanceTimer
from apps import App

from .artnet_bars import ArtNetBars
from .board import RenderBoard
from .pc_perception import PcPerception
from .perception_route import PerceptionRoute
from .pose.pipeline import pipeline_spec
from .recorded_perception import RecordedPerception
from .session import Session
from .settings import Settings, Stage, OakGroup, PerceptionSource
from .hd_trio_sequencer import HdTrioSequencer
from .intro import Intro
from .sound_extras import SoundExtras
from .render import HdTrioRender
from .series import Series, TIMER_SERIES

DATA_PATH = 'apps/hd_trio/data'
PROJECTION: Projection = Projection.PERSPECTIVE     # each camera's straight image
SQUARE: bool = True                                 # each camera's frame square, with the detector made for it
CAM_PLAYERS: int = 1                                # the players one camera holds
POSE_MODEL: PoseDetectorModel = PoseDetectorModel.RTMPOSE_L


class HdTrioMain:
    def __init__(self, simulation: bool, interface: bool, args: list[str]) -> None:
        ArgumentParser(prog='hd_trio').parse_args(args)        # it has none of its own
        self.is_running: bool = False

        # SETTINGS
        self.settings = Settings()
        self.store = SettingsStore(f'{DATA_PATH}/settings')
        self.store.load_default_file(self.settings)
        self.settings.setup.camera.sim_enabled = simulation
        if not interface:
            self.settings.setup.panel.browser = False  # launcher override; the settings file cannot turn it back on
        self.settings.initialize()
        self.panel_server = PanelServer(self.settings, self.settings.setup.panel, self.store, 'HD Trio', on_exit=lambda: self.render.stop())

        max_players: int = self.settings.setup.max_players
        num_cams: int = self.settings.setup.num_cams
        ps = self.settings.setup.pose

        # BLACKBOARD
        self.board = RenderBoard()

        # RECORDERS — what the app records: the camera's color, tilt and sensor, the PC's tracklets, the poses and the
        # masks. -sim plays the camera's tracks, which the PC's perception runs on as live, or with `perception.source`
        # RECORDING every track, whose tracklets, poses and masks take the perception's place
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
                                     self.camera_codec.headers)
        self.video_recorder = Recorder(self.settings.setup.sequencer.session.video, num_cams, codecs, data_path=DATA_PATH)

        # CAMERA
        self.cameras: list[Camera | replay.Camera] = []
        self.player: Player | None = None
        if self.settings.setup.camera.sim_enabled:
            self.player = Player(self.settings.setup.camera.simulator, num_cams, played, data_path=DATA_PATH)
        for i in range(num_cams):
            cam = self.settings.setup.camera.cameras[i]
            if self.player is not None and self.settings.setup.camera.replay:
                # the recordings on the host, without a device
                self.cameras.append(replay.Camera(self.player, self.camera_codec, self.tracklet_codec if self.recorded else None, cam,
                                                  cam.sensor, cam.imu, cam_id=i, requested_fps=cam.requested_fps))
            else:
                # the OAK-D, live or playing the recording on the device
                self.cameras.append(Camera(cam, i, clips=self.player, device=cam.device, imu=cam.imu, sensor=cam.sensor, ir_lights=cam.ir_lights,
                                           reprojection=cam.reprojection, projection=PROJECTION, square=SQUARE, warp=cam.warp,
                                           model_pipeline=ModelPipeline.OFF))
        self.frame_sync: CameraSync[CameraFrame] = CameraSync(self.settings.setup.camera.frame_sync, 'frame_sync')
        self.uploader = BatchUploader()    # a synced set of the cameras' frames onto the GPU as one batch, on its own thread
        # PERCEPTION — the PC's models on the uploaded images, or, with the recording as its source, each camera's
        # recorded tracklets, poses and masks in their place
        input_fps: float = self.settings.setup.input_fps     # the cameras' rate: each model's readout is judged against it
        self.perception: PerceptionRoute
        if self.recorded:
            assert self.player is not None      # the recording is the simulator's
            self.perception = RecordedPerception(self.player, self.pose_codec, self.masks_codec, self.cameras, max_players)
        else:
            self.perception = PcPerception(pc, self.uploader, num_cams, max_players, CAM_PLAYERS, POSE_MODEL, mask_size, input_fps)
        self.perception_frame_join = PerceptionFrameJoin(pc.perception_frame_join, (*self.perception.join_results, Poses),
                                                         num_cams, input_fps)
        # Its players and tracklets to the board (the perception monitor) and the recorder; what the join waits for to
        # the join; the masks to the recorder
        self.perception.add_players_callback(self.board.set_tracklets)
        self.perception.add_camera_tracklets_callback(self.board.set_camera_tracklets)
        self.perception.add_cam_tracklets_callback(partial(self.video_recorder.submit, self.tracklet_codec))
        self.perception.add_result_callback(self.perception_frame_join.submit)
        self.perception.add_masks_callback(partial(self.video_recorder.submit, self.masks_codec))

        # The camera's thread only hands its frames over: to the frames' sync and the recorder
        for camera in self.cameras:
            camera.add_frame_callback(self.frame_sync.submit)          # the live path first, the recorder after it
            camera.add_frame_callback(partial(self.video_recorder.submit, self.camera_codec))

        # THE FRAMES' SYNC hands its set to the uploader, on its own thread; the uploader's hand-offs, in order on its
        # thread: each uploaded image to the perception frame join, then on the PC the set's snapshot, which the route wired
        self.frame_sync.add_set_callback(self.uploader.submit_set)
        self.uploader.add_finished_gpu_image_callback(self.perception_frame_join.submit_image)
        # The join's frames, each camera's image with its crops, masks and poses of one capture, to the render's board
        self.perception_frame_join.add_frame_callback(self.board.set_perception_frame)
        self.perception_frame_join.add_latency_callback(partial(self.board.set_time_sample, Series.CAPTURE_LATENCY))

        # POSE PIPELINE — the stages are declared in pose/pipeline.py. Perception's poses drive the frame domain;
        # the render tick drives the output domain (LERP). Every stage's frames go to the board and the session's pose
        # recorder; the board also reads each stage's window; perception's pose sets go to the video recorder with their
        # frames.
        features.configure_features(max_players)
        self.similarity_hold = nodes.SimilarityResultHold()              # the threaded analytics' way back into SMOOTH
        self.pipeline = pipeline.PosePipeline(ps.pose_pipeline, pipeline_spec(ps, self.perception, POSE_MODEL.card.aspect_ratio,
                                                                                   self.similarity_hold))
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.board.set_frames, stage))
            self.board.set_window_source(stage, self.pipeline.window(stage))
        self.pipeline.add_latency_callback(Stage.RAW, partial(self.board.set_time_sample, Series.POSE_LATENCY_RAW))
        self.pipeline.add_latency_callback(Stage.SMOOTH, partial(self.board.set_time_sample, Series.POSE_LATENCY_SMOOTH))
        self.perception.add_pose_set_callback(self._record_poses)     # each image set's poses, with the video
        self.perception.add_pose_set_callback(self._on_pose_set)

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
        self.perception_health = PerceptionHealth([*self.perception.streams, self.perception_frame_join.meters],
                                                  pc.perception_health)

        # RENDER
        self.render = HdTrioRender(self.board, self.settings.setup.render, self.settings.setup.flow, self.intro, num_cams, max_players, self.cameras, lambda: player_gates(pc.player_selector),
                                   partial(self.pipeline.pose_at, Stage.LERP))
        for camera in self.cameras:
            self.render.add_update_callback(camera.update)
        self.render.add_update_callback(self.camera_health.update)
        self.render.add_update_callback(self.sequencer.update)
        self.render.add_update_callback(self.intro.update)
        self.render.add_update_callback(self.perception.update)
        self.render.add_update_callback(self.perception_frame_join.update)
        self.render.add_update_callback(self.perception_health.update)     # after the readouts it reads
        self.render.add_update_callback(self._update_poses)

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
        PerformanceTimer.add_sample_callback(self._on_timer_sample)

    def start(self) -> None:
        self.panel_server.start()

        # The pipeline and the join before perception, perception before the uploader: each stage's inputs come once it runs
        self.pipeline.start()
        self.perception_frame_join.start()
        self.perception.start()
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
        self.perception.wait_ready()

    def _on_timer_sample(self, name: str, time_ms: float, timestamp: float) -> None:
        series: Series | None = TIMER_SERIES.get(name)
        if series is not None:
            self.board.set_time_sample(series, time_ms, timestamp)

    def _on_pose_set(self, poses: FrameDict | None, timestamps: dict[int, float]) -> None:
        """Each image set's poses, on the pose model's thread, to the perception frame join, one result a camera."""
        self.perception_frame_join.submit(*Poses.by_camera(poses, timestamps))

    def _record_poses(self, poses: FrameDict | None, timestamps: dict[int, float]) -> None:
        """An image set's poses with its capture times, on the producer's thread, to the recorder as they are; it packs
        them on its own thread. A set not run has none."""
        self.video_recorder.submit(self.pose_codec, (poses, timestamps))

    def _update_poses(self, now: float) -> None:
        """The render tick drives the pipeline's output domain (LERP) at the frame's time."""
        self.pipeline.update(pipeline.Domain.OUTPUT, now)

    def _on_straighten(self, value: bool | None = None) -> None:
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

        if self.player:
            self.player.stop()
        self.intro.stop()
        self.settings.setup.camera.unbind(OakGroup.straighten, self._on_straighten)
        for camera in self.cameras:
            camera.stop()
        self.frame_sync.stop()
        self.uploader.stop()
        self.perception.stop()
        self.pipeline.stop()
        self.perception_frame_join.stop()
        self.video_recorder.stop()

        self.osc_sound.stop()

        for artnet in self.artnet_controllers:
            artnet.stop()

        self.session_osc.stop()

        self.window_correlation.stop()

        for camera in self.cameras:
            camera.join(timeout=10)

    def _on_osc_start_recording(self, *_) -> None:
        self.session.start()

    def _on_osc_stop_recording(self, *_) -> None:
        self.session.end()

    def _on_osc_group_id(self, gid: str, *_) -> None:
        self.settings.setup.sequencer.session.name = gid


_: type[App] = HdTrioMain
