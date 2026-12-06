"""Low Flow — single-camera 2D fluid installation.

Runs in `.venv`, the depthai 3 venv (`scripts\\install.bat`), on one OAK4, without depth. `-sim` plays the
recordings' video on the host with the replay backend, with no camera attached, or with `replay` off through the
OAK4.
"""

import time
from collections.abc import Callable
from functools import partial

from modules.camera import CameraMasks, CameraHealth, CameraTracklets, TiltCorrection, TrackletDict
from modules.camera.oak4 import Camera, direct_size, picker_gates
from modules.recording import Player, Recorder, Track, replay
from modules.settings import SettingsStore
from modules.panel import PanelServer
from modules.inout import OscSound
from modules.tracker import PerCamTracker, OcSortTracker, PlayerGates, player_gates
from modules.pose import pipeline, FrameDict, configure_features
from modules.perception import pose, person, segmentation, CameraPoseProducer, Crop, CropExtractor, FrameMasks, GpuImage, Perception, PerceptionFrameJoin, Masks, PersonDetectorModel, PersonSegmenterModel, PoseDetectorModel, SerialUploader
from modules.utils import PerformanceTimer

from .board import RenderBoard
from .camera_pipeline import LowFlowCameraPipeline
from .series import Series, TIMER_SERIES
from .pose.pipeline import pipeline_spec
from .settings import PerceptionDevice, PerceptionGroup, Settings, Stage
from .render import LowFlowRender

DATA_PATH = 'apps/low_flow/data'
TRACKS: list[Track] = [Track.VIDEO, Track.TRACKLETS, Track.POSES, Track.PLAYERS]     # what the app plays and records


class LowFlowMain:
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
        on_camera: bool = perception.device == PerceptionDevice.CAMERA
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
        self.camera_pipelines: list[LowFlowCameraPipeline] = []     # on CAMERA, each camera's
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
                self.cameras.append(replay.Camera(self.player, cam, cam.sensor, cam.imu, None, i, correction,
                                                  requested_fps=cam.requested_fps))
        else:
            for i in range(num_cams):           # live, or in -sim fed the recordings: on CAMERA with its pipeline
                cam = self.settings.setup.camera.cameras[i]
                camera_pipeline: LowFlowCameraPipeline | None = None
                if on_camera:
                    camera_pipeline = LowFlowCameraPipeline(i, perception.camera_person_detector,
                                                            perception.camera_pose_crop, max_players)
                    self.camera_pipelines.append(camera_pipeline)
                self.cameras.append(Camera(cam, cam_id=i, device=cam.device, imu=cam.imu, sensor=cam.sensor, reprojection=cam.reprojection, clips=self.player,
                                           pipeline=camera_pipeline))
        self.uploader = SerialUploader()    # the camera's hand-off: each frame onto the GPU as it comes, on its own thread
        # The camera's thread only hands its frames over: to the uploader and to the recorder as they came
        for source in self.cameras:
            source.add_frame_callback(self.uploader.submit_frame)           # the live path first, the recorder after it
            source.add_frame_callback(self.recorder.submit_frame)

        # PERCEPTION — where `device` says: on the PC or on the camera, each one pipeline from the image to the poses
        # and the masks; the other's groups are greyed
        self.person_detector: person.PersonDetector | None = None
        self.tracker: PerCamTracker | None = None
        self.segmenter: segmentation.PersonSegmenter | None = None
        self._players: dict[int, TrackletDict[None]] = {}      # each camera's newest of its own, on the uploader's thread
        self.pose_producer: pose.PoseDetector | CameraPoseProducer
        if on_camera:
            self._camera_perception(perception, replaying, max_players)
        else:
            self._pc_perception(perception, num_cams, max_players)
        self.perception = Perception(max_players, self.crops, self.pose_producer, self.person_detector)
        # The tracklets in the straight image: to the board, the tracker's update or the camera's players, and the recorder
        self.uploader.add_tracklet_callback(self.board.set_camera_tracklets)
        self.uploader.add_tracklet_callback(self._on_tracklets)
        self.uploader.add_tracklet_callback(self.recorder.submit_tracklets)

        # POSE PIPELINE — the stages are declared in pose/pipeline.py. Perception's poses drive the frame domain;
        # the render tick drives the output domain (LERP). Every stage's frames
        # go to the board and the sound; the board also reads each stage's window.
        self.pipeline = pipeline.PosePipeline(p.pose_pipeline, pipeline_spec(p, self.perception))
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.board.set_frames, stage))
            self.pipeline.add_frames_callback(stage, partial(self.osc_sound.submit_frames, stage))
            self.board.set_window_source(stage, self.pipeline.window(stage))
        self.pipeline.add_latency_callback(Stage.RAW, partial(self.board.set_time_sample, Series.POSE_LATENCY_RAW))
        self.perception.add_pose_set_callback(self._record_poses)     # each image set's poses, with the video
        self.pipeline.add_latency_callback(Stage.SMOOTH, partial(self.board.set_time_sample, Series.POSE_LATENCY_SMOOTH))

        # THE UPLOADER'S HAND-OFFS, in order on its thread: each uploaded image to the perception frame join and
        # the camera's interval, then its snapshot to perception
        self.uploader.add_finished_gpu_image_callback(self.perception_frame_join.submit_image)
        self.uploader.add_finished_gpu_image_callback(self._on_image)
        self.uploader.add_snapshot_callback(self.perception.submit)
        # PERCEPTION FRAME JOIN — each uploaded image and its masks, as one frame on the board
        self.perception_frame_join.add_frame_callback(self.board.set_perception_frame)
        self.perception_frame_join.add_latency_callback(partial(self.board.set_time_sample, Series.CAPTURE_LATENCY))

        # CAMERA HEALTH — the camera's verdict, as one pinned light
        self.camera_health = CameraHealth(self.cameras, self.settings.setup.camera.camera_health)

        # RENDER
        self.render = LowFlowRender(self.board, self.settings.setup.render, self.settings.setup.flow, self.settings.setup.render.window, self.settings.setup.render.recorder, f'{DATA_PATH}/screen_recordings',
                                            self._gates(perception), num_cams=len(self.cameras), max_players=max_players)
        self.render.add_exit_callback(self.stop)
        for camera in self.cameras:
            self.render.add_update_callback(camera.update)
        self.render.add_update_callback(self.camera_health.update)

        self.render.add_update_callback(self.perception_frame_join.update)
        self.render.add_update_callback(self._update_poses)

        # Every loop of a recording starts the flow from rest, so two runs of one clip compare
        if self.player:
            self.player.add_loop_callback(self.render.reset_flow)

        # TIME SERIES — the timings the time series layer plots
        self._last_camera_frame: dict[int, float] = {}
        PerformanceTimer.add_sample_callback(self._on_timer_sample)

    def _pc_perception(self, perception: PerceptionGroup, num_cams: int, max_players: int) -> None:
        """The perception on the PC: the camera's YOLO26n finds the people in each image, OC-SORT tracks them per
        camera, the tracker picks the players, the crop step cuts each player's crops, RTMPose finds the poses and RVM
        the masks, at the cameras' delivered rows: the largest a player can be."""
        perception.camera_person_detector.set_inactive()
        perception.camera_pose_crop.set_inactive()
        self.person_detector = person.PersonDetector(PersonDetectorModel.YOLO26N, perception.person_detector, perception.person_detector_runner)     # the OAK4's
        for i in range(num_cams):
            oc_sort_tracker = OcSortTracker(i)
            self.person_detector.add_detection_callback(oc_sort_tracker.submit_detection)
            oc_sort_tracker.add_tracklet_callback(self.uploader.submit_tracklets)
        self.tracker = PerCamTracker(perception.tracker, num_cams, max_players)
        self.uploader.add_tracklet_callback(self.tracker.submit_cam_tracklets)
        self.tracker.add_tracklet_callback(self._on_players)
        rows: int = max(direct_size(cam.sensor.resolution)[1] for cam in self.settings.setup.camera.cameras[:num_cams])
        self.segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, perception.person_segmenter, perception.person_segmenter_runner,
                                                      max_players, segmentation.crop_size(rows))
        pose_detector = pose.PoseDetector(PoseDetectorModel.RTMPOSE_L, perception.pose_detector, perception.pose_detector_runner, max_players)
        # Each crop is cut at its model's input size: one antialiased resample from the camera frame
        self.crops = CropExtractor((perception.pose_detector, pose_detector.card.width, pose_detector.card.height, pose_detector),
                                   (perception.person_segmenter, *self.segmenter.crop_size, self.segmenter), max_players=max_players)
        self.crops.add_set_callback(pose_detector.submit)
        pose_detector.add_pose_set_callback(self.crops.set_last_poses)     # a lost player is cut around its last pose
        self.crops.add_image_callback(self.segmenter.submit, perception.person_segmenter)
        self.pose_producer = pose_detector
        # The image and RVM's masks of one moment, for the render; the crop step, on perception's thread, tells the
        # join which images' masks come
        self.perception_frame_join = PerceptionFrameJoin(perception.perception_frame_join, (Masks,))
        self.crops.add_asked_callback(self._on_masks_asked, perception.person_segmenter)
        self.segmenter.add_segmentation_callback(self._on_masks)
        for i in range(num_cams):
            self.recorder.expect_tracks(i, tracklets=True, poses=True)

    def _camera_perception(self, perception: PerceptionGroup, replaying: bool, max_players: int) -> None:
        """The perception on the camera: its camera pipeline finds the people, tracks them, picks the players and finds their
        poses and masks; the PC takes them as they come, with no tracker of its own. In a replay the recording's
        players and poses come as the camera's; the recording holds no masks."""
        for group in (perception.person_detector_runner, perception.pose_detector_runner, perception.person_segmenter,
                      perception.person_segmenter_runner):
            group.set_inactive()
        self.pose_producer = CameraPoseProducer(max_players)
        for source in self.cameras:                                 # tracklets with its players
            source.add_tracklet_callback(self.uploader.submit_tracklets)
        pose_sources: list[LowFlowCameraPipeline | replay.Camera] = [*self.camera_pipelines,
                                                                     *(c for c in self.cameras if isinstance(c, replay.Camera))]
        for pose_source in pose_sources:
            pose_source.add_poses_callback(self.pose_producer.submit)
        self.crops = CropExtractor(max_players=max_players)
        # The image and the camera's masks of one moment, for the render, which refines them
        self.perception_frame_join = PerceptionFrameJoin(perception.perception_frame_join, () if replaying else (FrameMasks,))
        for camera_pipeline in self.camera_pipelines:
            camera_pipeline.add_masks_callback(self._on_camera_masks)
        # What each camera's frames wait for from the first: its tracklets with the players held and the poses; of a
        # replay those the recording plays (`_expect_played_tracks`)
        for source in self.cameras:
            self.recorder.expect_tracks(source.cam_id, tracklets=not replaying, poses=not replaying, players=not replaying)
        if self.player is not None and replaying:
            self.player.add_jump_callback(partial(self._expect_played_tracks, self.player))

    def start(self) -> None:
        self.panel_server.start()

        # The models before perception, perception before the uploader: each stage's inputs come once it runs
        if self.person_detector is not None:
            self.person_detector.start()
        self.pose_producer.start()
        if self.segmenter is not None:
            self.segmenter.start()
        self.pipeline.start()
        self.perception.start()
        self.perception_frame_join.start()
        if self.tracker is not None:
            self.tracker.start()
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

    def _on_masks_asked(self, timestamp: float, cam_id: int, asked: FrameDict | None) -> None:
        """An image's segmentation crops, on perception's thread: the perception frame join hears whether RVM's masks
        come for the image, so a frame without a player does not wait."""
        assert self.segmenter is not None
        self.perception_frame_join.expect(cam_id, timestamp, bool(asked) and self.segmenter.settings.enabled)

    def _on_masks(self, poses: FrameDict, masks: segmentation.ImageDict) -> None:
        """RVM's masks, on its thread, to the perception frame join, one result a camera."""
        self.perception_frame_join.submit(*Masks.by_camera(poses, masks))

    def _on_camera_masks(self, masks: CameraMasks) -> None:
        """The camera's masks of one frame, on its callback thread, to the perception frame join as they came, queued."""
        self.perception_frame_join.submit(FrameMasks.of(masks))

    def _record_poses(self, poses: FrameDict, timestamps: dict[int, float]) -> None:
        """An image set's poses with its capture times, on the producer's thread, to the recorder as they are: their
        hand-over, stamped here; the recorder packs them on its own thread."""
        self.recorder.submit_poses(poses, timestamps, time.perf_counter())

    def _expect_played_tracks(self, player: Player) -> None:
        """A recording starts to play on the camera's perception, on the player's thread: the recorder hears whether
        tracklets, poses and players come, which they do where the camera's frames play them."""
        for source in self.cameras:
            c: int = source.cam_id
            self.recorder.expect_tracks(c, tracklets=player.plays(c, Track.TRACKLETS), poses=player.plays(c, Track.POSES),
                                        players=player.plays(c, Track.PLAYERS))

    def _on_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The camera's tracklets, on the uploader's thread: the tracker's update at their capture time, once they have
        reached its queue; without a tracker the players the camera holds, with every other camera's newest."""
        if self.tracker is not None:
            self.tracker.update(cam_tracklets.timestamp)
        elif cam_tracklets.players is not None:
            self._players[cam_tracklets.cam_id] = cam_tracklets.players
            self._on_players({slot: player for players in self._players.values() for slot, player in players.items()})

    def _on_players(self, players: TrackletDict[None]) -> None:
        """The players, the tracker's or the camera's: to perception, and to the board for the perception monitor."""
        self.perception.set_tracklets(players)
        self.board.set_tracklets(players)

    def _gates(self, perception: PerceptionGroup) -> Callable[[], PlayerGates]:
        """The picker's gates the perception monitor draws: the camera's where it picks, else the PC tracker's."""
        if self.tracker is None:
            return lambda: PlayerGates(*picker_gates(perception.camera_pose_crop))
        return lambda: player_gates(perception.tracker)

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
        self.perception.stop()
        self.pipeline.stop()
        self.recorder.stop()

        if self.tracker is not None:
            self.tracker.stop()
        self.osc_sound.stop()

        self.pose_producer.stop()
        if self.segmenter is not None:
            self.segmenter.stop()
        self.perception_frame_join.stop()
        if self.person_detector is not None:
            self.person_detector.stop()

        for camera in self.cameras:
            camera.join(timeout=10)

        self.is_finished = True
