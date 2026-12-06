"""Deep Flow — single-camera 3D volumetric fluid installation.

Runs in `.venv`, the depthai 3 venv (`scripts\\install.bat`), on one OAK4. `-sim` plays the
recordings on the host with the replay backend, with no camera attached, or with `replay` off their color through the
OAK4, their depth beside it.
"""

import time
from functools import partial

from modules.camera import CameraHealth, CameraTracklets, TiltCorrection, TrackletDict
from modules.camera.oak4 import Camera, picker_gates
from modules.recording import Player, Recorder, Track, replay
from modules.settings import SettingsStore
from modules.panel import PanelServer
from modules.inout import OscSound
from modules.tracker import PlayerGates
from modules.pose import pipeline, FrameDict, configure_features
from modules.perception import CameraPoseProducer, GpuDepth, GpuImage, Depth, PerceptionFrameJoin, SerialUploader
from modules.utils import PerformanceTimer

from .board import RenderBoard
from .camera_pipeline import DeepFlowCameraPipeline
from .series import Series, TIMER_SERIES
from .pose.pipeline import pipeline_spec
from .settings import Settings, Stage
from .render import DeepFlowRender

DATA_PATH = 'apps/deep_flow/data'
TRACKS: list[Track] = [Track.VIDEO, Track.DEPTH, Track.CONFIDENCE, Track.TRACKLETS, Track.POSES, Track.PLAYERS]     # what the app plays and records


class DeepFlowMain:
    def __init__(self, simulation: bool = False, interface: bool = True) -> None:

        self.is_running: bool = False
        self.is_finished: bool = False

        # SETTINGS
        self.settings = Settings()
        self.store = SettingsStore(f'{DATA_PATH}/settings', default_startup='settings')
        self.store.load_startup(self.settings)
        self.settings.setup.camera.sim_enabled = simulation
        if not interface:
            self.settings.setup.panel.browser = False  # launcher override; the settings file cannot turn it back on
        self.settings.initialize()
        camera = self.settings.setup.camera
        replaying: bool = camera.sim_enabled and camera.replay      # a recording played on the PC, not fed to the OAK4
        perception = self.settings.setup.perception
        self.panel_server = PanelServer(self.settings, self.settings.setup.panel, self.store, on_exit=self.stop)

        max_players: int = self.settings.setup.max_players
        num_cams: int = self.settings.setup.num_cams
        p = self.settings.setup.pose

        # BLACKBOARD
        self.board = RenderBoard()
        self.osc_sound = OscSound(self.settings.setup.inout.osc_sound, max_players)

        # CAMERA
        configure_features(max_players)

        self.cameras: list[Camera | replay.Camera] = []
        pose_sources: list[DeepFlowCameraPipeline | replay.Camera] = []     # each camera's poses: its pipeline's, or the recording's
        self.player: Player | None = None
        # Live and in -sim: a recording played can be recorded again, with what the app found in it (its poses)
        self.recorder: Recorder = Recorder(self.settings.setup.camera.recorder, num_cams, data_path=DATA_PATH, depth=Track.DEPTH in TRACKS)
        if self.settings.setup.camera.sim_enabled:
            self.player = Player(self.settings.setup.camera.simulator, num_cams, TRACKS, data_path=DATA_PATH, nv12=True)     # as the camera hands its frames
        if self.player is not None and replaying:
            # the recordings on the host, without a device
            for i in range(num_cams):
                cam = self.settings.setup.camera.cameras[i]
                correction = TiltCorrection(cam.reprojection.tilt_correction, cam.reprojection.view_tilt,
                                            int(cam.reprojection.rotation))
                played = replay.Camera(self.player, cam, cam.sensor, cam.imu, cam.depth, i, correction,
                                       requested_fps=cam.requested_fps)
                self.cameras.append(played)
                pose_sources.append(played)
        else:
            for i in range(num_cams):           # live, or in -sim fed the recordings, their depth beside
                cam = self.settings.setup.camera.cameras[i]
                camera_pipeline = DeepFlowCameraPipeline(i, perception.camera_person_detector,
                                                         perception.camera_pose_crop, max_players)
                self.cameras.append(Camera(cam, cam_id=i, device=cam.device, imu=cam.imu, sensor=cam.sensor, reprojection=cam.reprojection, depth=cam.depth, ir_lights=cam.ir_lights, clips=self.player,
                                           pipeline=camera_pipeline))
                pose_sources.append(camera_pipeline)
        self.uploader = SerialUploader()    # the camera's hand-off: each frame onto the GPU as it comes, on its own thread
        # POSES — the camera pipeline's, in a replay the recording's as the camera's, made into the pose pipeline's frames
        self.pose_producer = CameraPoseProducer(max_players)
        for source in pose_sources:
            source.add_poses_callback(self.pose_producer.submit)
        self.perception_frame_join = PerceptionFrameJoin(perception.perception_frame_join,(Depth,))    # the color and depth of one moment, for the render; it reads the newest poses at its tick

        # The camera's thread only hands its frames and tracklets over: the frames to the uploader and to the recorder
        # as they came, the tracklets to the uploader, which straightens them with their frame and hands them, with the
        # players the camera holds, to the board and the recorder. The camera's tracking is the only one: no tracker here.
        for source in self.cameras:
            source.add_frame_callback(self.uploader.submit_frame)           # the live path first, the recorder after it
            source.add_frame_callback(self.recorder.submit_frame)
            source.add_tracklet_callback(self.uploader.submit_tracklets)
        # What each camera's frames wait for from the first: tracklets with the players held, of a replay where the
        # recording plays them (`_expect_played_tracks`), and the poses, of a replay so too
        for i in range(num_cams):
            self.recorder.expect_tracks(i, tracklets=not replaying, poses=not replaying, players=not replaying)
        if self.player is not None and replaying:
            self.player.add_jump_callback(partial(self._expect_played_tracks, self.player))
        # The tracklets in the straight image: to the board, their players to it for the perception monitor, and to
        # the recorder
        self._players: dict[int, TrackletDict[None]] = {}          # each camera's newest, on the uploader's thread
        self.uploader.add_tracklet_callback(self.board.set_camera_tracklets)
        self.uploader.add_tracklet_callback(self._on_tracklets)
        self.uploader.add_tracklet_callback(self.recorder.submit_tracklets)

        # POSE PIPELINE — the stages are declared in pose/pipeline.py. The producer's poses drive the frame domain;
        # the render tick drives the output domain (LERP). Every stage's frames
        # go to the board and the sound; the board also reads each stage's window.
        self.pipeline = pipeline.PosePipeline(p.pose_pipeline, pipeline_spec(p, self.pose_producer))
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.board.set_frames, stage))
            self.pipeline.add_frames_callback(stage, partial(self.osc_sound.submit_frames, stage))
            self.board.set_window_source(stage, self.pipeline.window(stage))
        self.pipeline.add_latency_callback(Stage.RAW, partial(self.board.set_time_sample, Series.POSE_LATENCY_RAW))
        self.pose_producer.add_pose_set_callback(self._record_poses)     # each frame's poses, with the video
        self.pipeline.add_latency_callback(Stage.SMOOTH, partial(self.board.set_time_sample, Series.POSE_LATENCY_SMOOTH))

        # THE UPLOADER'S HAND-OFFS, in order on its thread: each uploaded image to the perception frame join and
        # the camera's interval; each uploaded depth to the perception frame join
        self.uploader.add_finished_gpu_image_callback(self.perception_frame_join.submit_image)
        self.uploader.add_finished_gpu_image_callback(self._on_image)
        self.uploader.add_finished_gpu_depth_callback(self._on_depth)

        # PERCEPTION FRAME JOIN — each uploaded image and its depth, as one frame on the board
        self.perception_frame_join.add_frame_callback(self.board.set_perception_frame)
        self.perception_frame_join.add_latency_callback(partial(self.board.set_time_sample, Series.CAPTURE_LATENCY))

        # CAMERA HEALTH — the camera's verdict, as one pinned light
        self.camera_health = CameraHealth(self.cameras, self.settings.setup.camera.camera_health)

        # RENDER
        self.render = DeepFlowRender(self.board, self.settings.setup.render, self.settings.setup.flow, self.settings.setup.render.window, self.settings.setup.render.recorder, f'{DATA_PATH}/screen_recordings',
                                     lambda: PlayerGates(*picker_gates(perception.camera_pose_crop)), num_cams=len(self.cameras), max_players=max_players)
        self.render.add_exit_callback(self.stop)
        for source in self.cameras:
            self.render.add_update_callback(source.update)
        self.render.add_update_callback(self.camera_health.update)

        self.render.add_update_callback(self.perception_frame_join.update)
        self.render.add_update_callback(self._update_poses)

        # Every loop of a recording starts on clear water, so two runs of one clip compare
        if self.player:
            self.player.add_loop_callback(self.render.reset_fluid)

        # TIME SERIES — the timings the time series layer plots
        self._last_camera_frame: dict[int, float] = {}
        PerformanceTimer.add_sample_callback(self._on_timer_sample)

    def start(self) -> None:
        self.panel_server.start()

        # The pipeline before the producer, the stages before the cameras: each stage's inputs come once it runs
        self.pipeline.start()
        self.pose_producer.start()
        self.perception_frame_join.start()
        self.uploader.start()
        for camera in self.cameras:
            camera.start()

        self.osc_sound.start()

        if self.player:
            self.player.start()
        self.recorder.start()

        self.is_running = True

    def _on_image(self, image: GpuImage) -> None:
        """An uploaded image, on the uploader's thread: the camera's interval."""
        last: float | None = self._last_camera_frame.get(image.cam_id)
        self._last_camera_frame[image.cam_id] = image.timestamp
        if last is not None:
            self.board.set_time_sample(Series.CAMERA_INTERVAL, (image.timestamp - last) * 1000.0, image.timestamp)

    def _record_poses(self, poses: FrameDict, timestamps: dict[int, float]) -> None:
        """A frame's poses with its capture time, on the producer's thread, to the recorder as they are: their
        hand-over, stamped here; the recorder packs them on its own thread."""
        self.recorder.submit_poses(poses, timestamps, time.perf_counter())

    def _expect_played_tracks(self, player: Player) -> None:
        """A recording starts to play, on the player's thread: the recorder hears whether tracklets, poses and players
        come, which they do where the camera's frames play them."""
        for source in self.cameras:
            c: int = source.cam_id
            self.recorder.expect_tracks(c, tracklets=player.plays(c, Track.TRACKLETS), poses=player.plays(c, Track.POSES),
                                        players=player.plays(c, Track.PLAYERS))

    def _on_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's tracklets in the straight image, on the uploader's thread: the players it holds, with every other
        camera's newest, to the board; none of a replay whose recording holds no players."""
        if cam_tracklets.players is None:
            return
        self._players[cam_tracklets.cam_id] = cam_tracklets.players
        self.board.set_tracklets({slot: player for players in self._players.values() for slot, player in players.items()})

    def _on_depth(self, depth: GpuDepth) -> None:
        """An uploaded depth, on the uploader's thread, to the perception frame join."""
        self.perception_frame_join.submit(Depth.of(depth))

    def _on_timer_sample(self, name: str, time_ms: float, timestamp: float) -> None:
        series: Series | None = TIMER_SERIES.get(name)
        if series is not None:
            self.board.set_time_sample(series, time_ms, timestamp)

    def _update_poses(self, now: float) -> None:
        """The render tick drives the pipeline's output domain (LERP) at the frame's time."""
        self.pipeline.update(pipeline.Domain.OUTPUT, now)

    def stop(self) -> None:
        if not self.is_running:
            return
        self.is_running = False

        PerformanceTimer.remove_sample_callback(self._on_timer_sample)
        self.panel_server.stop()

        self.render.stop()

        if self.player:
            self.player.stop()
        for camera in self.cameras:
            camera.stop()
        self.uploader.stop()
        self.pipeline.stop()
        self.recorder.stop()

        self.osc_sound.stop()

        self.pose_producer.stop()
        self.perception_frame_join.stop()

        for camera in self.cameras:
            camera.join(timeout=10)

        self.is_finished = True
