"""Low Flow — single-camera 2D fluid installation.

Runs in `.venv`, the depthai 3 venv (`scripts\\install.bat`), on one OAK4, without depth. `-sim` plays the
recordings' video on the host with the replay backend, with no camera attached, or with `replay` off through the
OAK4.
"""

import time
from functools import partial

from modules.camera import CameraSource, CameraHealth, CameraTracklets, TiltCorrection
from modules.camera.oak4 import Camera
from modules.recording import ChunkTimer, Player, Recorder, Track, replay
from modules.settings import SettingsStore
from modules.panel import PanelServer
from modules.inout import OscSound
from modules.tracker import PerCamTracker, OcSortTracker
from modules.pose import pipeline, FrameDict, configure_features
from modules.inference import pose, person, segmentation, CameraCropJoin, CameraPoseJoin, CropExtractor, CropExtractorSettings, GpuImage, Inference, RecordedPoses, InferenceFrameJoin, Masks, SerialUploader
from modules.utils import PerformanceTimer

from .board import RenderBoard
from .series import Series, TIMER_SERIES
from .pose.pipeline import pipeline_spec
from .pose.producer_type import camera_picks, host_detects, model_chain, plays_poses, reprojection_placement, running_producer_type
from .settings import PoseProducerType, Settings, Stage
from .stages import STAGES
from .render import LowFlowRender

DATA_PATH = 'apps/low_flow/data'


class LowFlowMain:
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
        camera = self.settings.setup.camera
        replaying: bool = camera.sim_enabled and camera.replay      # a recording played on the PC, not fed to the OAK4
        inference = self.settings.setup.inference
        producer_type = running_producer_type(inference.pose_producer, replaying)
        self.panel_server = PanelServer(self.settings, self.settings.setup.panel, self.store, on_exit=self.stop, stages=STAGES)

        max_players: int = self.settings.setup.max_players
        num_cams: int = self.settings.setup.num_cams
        p = self.settings.setup.pose

        # BLACKBOARD
        self.board = RenderBoard()
        self.osc_sound = OscSound(self.settings.setup.inout.osc_sound)

        # CAMERA
        configure_features(max_players)

        self.cameras: list[CameraSource] = []
        self.player: Player | None = None
        # Live and in -sim: a recording played can be recorded again, with what the app found in it (its poses)
        self.recorder: Recorder = Recorder(self.settings.setup.camera.recorder, data_path=DATA_PATH)
        self.chunk_timer = ChunkTimer(self.settings.setup.camera.control)       # splits the recording into chunks
        self.person_detector: person.PersonDetector | None = None      # the PC detector, live and in playback: the last model of inference
        self.oc_sort_trackers: list[OcSortTracker] = []                     # its boxes into each camera's tracklets
        if host_detects(producer_type):
            self.person_detector = person.PersonDetector(inference.person_detector,person.Resolution.R640X512)     # the OAK4's
            self.oc_sort_trackers = [OcSortTracker(i) for i in range(num_cams)]
            for oc_sort_tracker in self.oc_sort_trackers:
                self.person_detector.add_detection_callback(oc_sort_tracker.submit_detection)
        if self.settings.setup.camera.sim_enabled:
            self.player = Player(self.settings.setup.camera.simulator, data_path=DATA_PATH, nv12=True)     # as the camera hands its frames
        if self.player is not None and replaying:
            # the recordings on the host, without a device
            for i in range(num_cams):
                cam = self.settings.setup.camera.cameras[i]
                correction = TiltCorrection(cam.tilt_correction, cam.view_tilt, int(cam.rotation), cam.projection)
                self.cameras.append(replay.Camera(self.player, cam.readings, i, correction, int(cam.rotation)))
        else:
            for i in range(num_cams):           # live, or in -sim fed the recordings
                self.cameras.append(Camera(self.settings.setup.camera.cameras[i], cam_id=i, clips=self.player,
                                           model_chain=model_chain(producer_type), pose_model=inference.pose.pose_model,
                                           detector=inference.person_detector, tracker=inference.tracker, crop=inference.pose_crop, max_players=max_players,
                                           reprojection_placement=reprojection_placement(producer_type)))
        self.tracker = PerCamTracker(inference.tracker, num_cams, max_players,
                                     camera_picks=camera_picks(producer_type, replaying))
        self.uploader = SerialUploader(self.settings.setup.camera.uploader)    # the camera's hand-off: each frame onto the GPU as it comes, on its own thread
        # INFERENCE — each uploaded image and the tracker's players, through the crop step (the pose model's crops at
        # their interval and the segmentation's every frame, in one pass, from the same images and boxes) to the models
        # The producer of the poses (`pose_producer`): the pose model, the recording's poses, which say what is cut (a
        # replay's camera's too), or the camera's, of its points and the crops it cut
        self.recorded_poses: RecordedPoses | None = None
        self.camera_pose_join: CameraPoseJoin | None = None
        if self.player is not None and plays_poses(producer_type, replaying):
            self.recorded_poses = RecordedPoses(self.player)
            self.player.add_frame_callback(self.recorded_poses.set_clip_frame)
            self.player.add_jump_callback(self.recorded_poses.clear_waiting)
        elif producer_type == PoseProducerType.CAMERA:
            self.camera_pose_join = CameraPoseJoin(inference.camera_pose_join)
        self.pose_producer: pose.PoseEstimator | RecordedPoses | CameraPoseJoin = (
            self.recorded_poses or self.camera_pose_join or pose.PoseEstimator(inference.pose))
        # Each crop is cut at its model's input size: one antialiased resample from the camera frame
        segmentation_crop = (inference.segmentation_crop, inference.segmentation.width, inference.segmentation.height)
        self.camera_crop_join: CameraCropJoin | None = None
        if self.camera_pose_join is not None:
            # The camera cuts the pose crops: the PC's are at its boxes as they are, each frame it posed
            as_cut = CropExtractorSettings(padding=0.0, max_players=max_players, interval=1)
            as_cut.initialize()
            pose_crops = CropExtractor((as_cut, inference.pose.width, inference.pose.height))
            pose_crops.add_set_callback(self.camera_pose_join.submit)
            self.camera_crop_join = CameraCropJoin(inference.camera_crop_join,pose_crops)
            for camera in self.cameras:
                assert isinstance(camera, Camera)                   # one that picks its players
                camera.add_crops_callback(self.camera_crop_join.submit_crops)
                camera.add_frame_callback(self.camera_crop_join.note_frame)
                camera.add_poses_callback(self.camera_pose_join.submit_cam_poses)
                camera.add_frame_callback(self.camera_pose_join.note_frame)
            self.crops = CropExtractor(segmentation_crop)
        else:
            self.crops = CropExtractor((inference.pose_crop, inference.pose.width, inference.pose.height),segmentation_crop, choice=self.recorded_poses)
            self.crops.add_set_callback(self.pose_producer.submit)
            self.pose_producer.add_pose_set_callback(self.crops.set_last_poses)     # a lost player is cut around its last pose
        # The segmentation, every frame, on its own crops
        self.segmenter = segmentation.Segmenter(inference.segmentation)
        self.crops.add_image_callback(self.segmenter.submit, inference.segmentation_crop)
        self.inference = Inference(inference.inference,max_players, self.crops, self.pose_producer, self.person_detector)
        # the image and the mask of one moment, for the render; the poses are not in it: the render takes the
        # interpolated poses at its tick
        self.inference_frame_join = InferenceFrameJoin(inference.inference_frame_join,(Masks,))

        # The camera's thread only hands its frames and tracklets over: the frames to the uploader and to the recorder
        # as they came, the tracklets to the uploader, which straightens them with their frame and hands them to the
        # tracker, the board and the recorder.
        # The tracklets are the OC-SORT trackers', or with the camera's poses the camera's: the tracker gets one source
        for camera in self.cameras:
            camera.add_frame_callback(self.uploader.submit_frame)           # the live path first, the recorder after it
            camera.add_frame_callback(self.recorder.submit_frame)
            if not host_detects(producer_type):
                camera.add_tracklet_callback(self.uploader.submit_tracklets)
        for oc_sort_tracker in self.oc_sort_trackers:
            oc_sort_tracker.add_tracklet_callback(self.uploader.submit_tracklets)
        # What each camera's frames wait for from the first: tracklets, of a replay with the camera's poses where the
        # recording holds them (`_expect_held_tracklets`), and the poses of each image set
        recorded_tracklets: bool = replaying and not host_detects(producer_type)
        for i in range(num_cams):
            self.recorder.expect_tracks(i, tracklets=not recorded_tracklets, poses=True)
        if self.player is not None and recorded_tracklets:
            self.player.add_jump_callback(partial(self._expect_held_tracklets, self.player))
        # The tracklets in the straight image: to the tracker, the board, the tracker's update and the recorder
        self.uploader.add_tracklet_callback(self.tracker.submit_cam_tracklets)
        self.uploader.add_tracklet_callback(self.board.set_camera_tracklets)
        self.uploader.add_tracklet_callback(self._on_tracklets)
        self.uploader.add_tracklet_callback(self.recorder.submit_tracklets)

        # The tracker's players to inference, and to the board for the input's monitor; the crop step, on inference's
        # thread, tells the masks asked to the inference frame join
        self.tracker.add_tracklet_callback(self.inference.set_tracklets)
        self.tracker.add_tracklet_callback(self.board.set_tracklets)
        self.crops.add_asked_callback(self._on_masks_asked, inference.segmentation_crop)

        # POSE PIPELINE — the stages are declared in pose/pipeline.py. Inference's poses drive the frame domain;
        # the render tick drives the output domain (LERP). Every stage's frames
        # go to the board and the sound; the board also reads each stage's window.
        self.pipeline = pipeline.PosePipeline(p.pose_pipeline, pipeline_spec(p, self.inference))
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.board.set_frames, stage))
            self.pipeline.add_frames_callback(stage, partial(self.osc_sound.submit_frames, stage))
            self.board.set_window_source(stage, self.pipeline.window(stage))
        self.pipeline.add_latency_callback(Stage.RAW, partial(self.board.set_time_sample, Series.POSE_LATENCY_RAW))
        self.inference.add_pose_set_callback(self._record_poses)     # each image set's poses, with the video
        self.pipeline.add_latency_callback(Stage.SMOOTH, partial(self.board.set_time_sample, Series.POSE_LATENCY_SMOOTH))

        # THE UPLOADER'S HAND-OFFS, in order on its thread: each uploaded image to the inference frame join, the board
        # and the camera's interval, then its snapshot to inference
        self.uploader.add_finished_gpu_image_callback(self.inference_frame_join.submit_image)
        self.uploader.add_finished_gpu_image_callback(self.board.set_camera_image)
        self.uploader.add_finished_gpu_image_callback(self._on_image)
        if self.camera_crop_join is not None:
            self.uploader.add_snapshot_callback(self.camera_crop_join.submit_snapshot)
        self.uploader.add_snapshot_callback(self.inference.submit)
        # INFERENCE FRAME JOIN — each uploaded image and its masks, as one frame on the board
        self.segmenter.add_segmentation_callback(self._on_masks)
        self.inference_frame_join.add_frame_callback(self.board.set_inference_frame)
        self.inference_frame_join.add_latency_callback(partial(self.board.set_time_sample, Series.CAPTURE_LATENCY))

        # CAMERA HEALTH — the camera's IMU reading and frame rate against the settings file, as one pinned badge
        self.camera_health = CameraHealth(self.settings.setup.camera.cameras, self.settings.setup.camera.camera_health)

        # RENDER
        self.render = LowFlowRender(self.board, self.settings.setup.render, self.settings.flow, self.settings.setup.windows, self.settings.setup.screen_recorder, f'{DATA_PATH}/screen_recordings',
                                            inference.tracker, num_cams=len(self.cameras), max_players=max_players)
        self.render.add_exit_callback(self.stop)
        for camera in self.cameras:
            self.render.add_update_callback(camera.update)
        self.render.add_update_callback(self.camera_health.update)

        self.render.add_update_callback(self.inference_frame_join.update)
        self.render.add_update_callback(self._update_poses)

        # Every loop of a recording starts the flow from rest, so two runs of one clip compare
        if self.player:
            self.player.add_loop_callback(self.render.reset_flow)

        # TIME SERIES — the timings the time series layer plots
        self._last_camera_frame: dict[int, float] = {}
        PerformanceTimer.add_sample_callback(self._on_timer_sample)

    def start(self) -> None:
        self.panel_server.start()

        # The models before inference, inference before the uploader: each stage's inputs come once it runs
        if self.person_detector is not None:
            self.person_detector.start()
        self.pose_producer.start()
        self.segmenter.start()
        self.pipeline.start()
        if self.camera_crop_join is not None:
            self.camera_crop_join.start()
        self.inference.start()
        self.inference_frame_join.start()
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
        """An image's segmentation crops, on inference's thread: the inference frame join hears whether masks
        come for the image, so a frame without a player does not wait."""
        self.inference_frame_join.expect(cam_id, timestamp, bool(asked) and self.settings.setup.inference.segmentation.enabled)

    def _on_masks(self, poses: FrameDict, masks: segmentation.ImageDict) -> None:
        """The segmentation's masks, on its thread, to the inference frame join, one result a camera."""
        self.inference_frame_join.submit(*Masks.by_camera(poses, masks))

    def _record_poses(self, poses: FrameDict, timestamps: dict[int, float]) -> None:
        """An image set's poses with its capture times, on the producer's thread, to the recorder as they are: their
        hand-over, stamped here; the recorder packs them on its own thread."""
        self.recorder.submit_poses(poses, timestamps, time.perf_counter())

    def _expect_held_tracklets(self, player: Player) -> None:
        """A recording starts to play, on the player's thread: the recorder hears whether tracklets come, which they do
        where the recording holds them."""
        for camera in self.cameras:
            self.recorder.expect_tracks(camera.cam_id, tracklets=Track.TRACKLETS in player.held, poses=True)

    def _on_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The camera's tracklets have reached the tracker's queue: its update, at their capture time."""
        self.tracker.update(cam_tracklets.timestamp)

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
        self.inference.stop()
        if self.camera_crop_join is not None:
            self.camera_crop_join.stop()
        self.pipeline.stop()
        self.chunk_timer.stop()
        self.recorder.stop()

        self.tracker.stop()
        self.osc_sound.stop()

        self.pose_producer.stop()
        self.segmenter.stop()
        self.inference_frame_join.stop()
        if self.person_detector is not None:
            self.person_detector.stop()

        for camera in self.cameras:
            camera.join(timeout=10)

        self.is_finished = True
