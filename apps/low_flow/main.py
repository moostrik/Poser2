"""Low Flow — single-camera 2D fluid installation.

Runs in `.venv`, the depthai 3 venv (`scripts\\install.bat`), on one OAK4, without depth. `-sim` plays the
recordings' video on the host with the replay backend, with no camera attached, or with `replay` off through the
OAK4.
"""

import time
from functools import partial

from modules.camera import CameraSource, CameraHealth, CameraTracklets, ModelChain, TiltCorrection
from modules.camera.oak4 import Camera
from modules.recording import ChunkTimer, Player, Recorder, replay
from modules.settings import SettingsStore
from modules.panel import PanelServer
from modules.inout import OscSound
from modules.tracker import OnePerCamTracker, SortTracker
from modules.pose import pipeline, FrameDict, configure_features, has_points
from modules.inference import pose, person, segmentation, CameraPoses, CropExtractor, GpuImage, Inference, RecordedPoses, InferenceFrame, InferenceFrameJoin, Masks, SerialUploader
from modules.utils import FPS, PerformanceTimer

from .board import RenderBoard
from .series import Series, TIMER_SERIES
from .pose.pipeline import pipeline_spec
from .pose.producer_type import require_camera_poses, running_producer_type
from .settings import PoseProducerType, Settings, Stage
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
        # The crop is the pose model's input, so it is cut at that size: one antialiased resample
        # from the camera frame, rather than a larger crop the runner scales down again. Derived
        # from the model so a change of pose model cannot silently reintroduce the second one.
        crop_settings = self.settings.setup.pose.pose_crop
        crop_settings.output_width = self.settings.setup.pose.pose.width
        crop_settings.output_height = self.settings.setup.pose.pose.height
        # The segmentation's crop likewise, at the segmentation model's size
        segmentation_crop = self.settings.setup.pose.segmentation_crop
        segmentation_crop.output_width = self.settings.setup.pose.segmentation.width
        segmentation_crop.output_height = self.settings.setup.pose.segmentation.height
        self.settings.initialize()
        camera = self.settings.setup.camera
        replaying: bool = camera.sim_enabled and camera.replay      # a recording played on the PC, not fed to the OAK4
        producer_type = running_producer_type(self.settings.setup.pose.pose_producer, replaying)
        require_camera_poses(producer_type, replaying, camera.cam_0.model_chain, camera.person_detector.enabled)
        self.panel_server = PanelServer(self.settings, self.settings.setup.panel, self.store, on_exit=self.stop)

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
        self.recorder: Recorder = Recorder(self.settings.setup.camera.recorder, straightened=False, data_path=DATA_PATH)  # the OAK4 delivers raw frames
        self.chunk_timer = ChunkTimer(self.settings.setup.camera.control)       # splits the recording into chunks
        self.person_detector: person.PersonDetector | None = None      # the PC detector, live and in playback: the last model of inference
        self.sort_trackers: list[SortTracker] = []                     # its boxes into each camera's tracklets
        if self.settings.setup.camera.person_detector.enabled:
            self.person_detector = person.PersonDetector(self.settings.setup.camera.person_detector)
            self.sort_trackers = [SortTracker(i) for i in range(num_cams)]
            for sort_tracker in self.sort_trackers:
                self.person_detector.add_detection_callback(sort_tracker.submit_detection)
        if self.settings.setup.camera.sim_enabled:
            self.player = Player(self.settings.setup.camera.simulator, data_path=DATA_PATH, nv12=True)     # as the camera hands its frames
        if self.player is not None and replaying:
            # the recordings on the host, without a device
            for i in range(num_cams):
                cam = self.settings.setup.camera.cameras[i]
                correction = TiltCorrection(cam.tilt_correction, cam.view_tilt, cam.mount, cam.projection)
                self.cameras.append(replay.Camera(self.player, cam.readings, i, correction, cam.mount))
        else:
            for i in range(num_cams):           # live, or in -sim fed the recordings
                self.cameras.append(Camera(self.settings.setup.camera.cameras[i], cam_id=i, clips=self.player))
        self.tracker = OnePerCamTracker(self.settings.setup.camera.tracker, num_cams)
        self.uploader = SerialUploader(self.settings.setup.camera.uploader)    # the camera's hand-off: each frame onto the GPU as it comes, on its own thread
        # INFERENCE — each uploaded image and the tracker's players, through the crop step (the pose model's crops at
        # their interval and the segmentation's every frame, in one pass, from the same images and boxes) to the models
        # The producer of the poses (`pose_producer`): the pose model, the recording's poses, which say what is cut, or
        # the camera's, of its keypoints and the tracker's players
        self.recorded_poses: RecordedPoses | None = None
        self.camera_poses: CameraPoses | None = None
        if self.player is not None and producer_type == PoseProducerType.RECORDED:
            self.recorded_poses = RecordedPoses(self.player)
            self.player.add_frame_callback(self.recorded_poses.set_clip_frame)
            self.player.add_jump_callback(self.recorded_poses.clear_waiting)
        elif producer_type == PoseProducerType.CAMERA:
            self.camera_poses = CameraPoses(p.camera_poses)
            self.uploader.add_tracklet_callback(self.camera_poses.submit_cam_tracklets)
            self.tracker.add_tracklet_callback(self.camera_poses.set_tracklets)     # before inference's, which poses them
        self.pose_producer: pose.PoseEstimator | RecordedPoses | CameraPoses = (
            self.recorded_poses or self.camera_poses or pose.PoseEstimator(p.pose))
        self.crops = CropExtractor(p.pose_crop, p.segmentation_crop, choice=self.recorded_poses)
        # The segmentation, every frame, on its own crops
        self.segmenter = segmentation.Segmenter(p.segmentation)
        self.crops.add_image_callback(self.segmenter.submit, p.segmentation_crop)
        self.crops.add_image_callback(self.pose_producer.submit)
        self.inference = Inference(p.inference, max_players, self.crops, self.pose_producer, self.person_detector)
        # the image and the mask of one moment, for the render; the poses are not in it: the render takes the
        # interpolated poses at its tick
        self.inference_frame_join = InferenceFrameJoin(p.inference_frame_join, (Masks,))
        self.inference_frame_rate: FPS = FPS()                                # the frames it hands on, for the panel's cadence
        self.pose_rate: FPS = FPS()                                           # the pose sets with points, likewise

        # The camera's thread only hands its frames and tracklets over: the frames to the uploader and to the recorder
        # as they came, the tracklets to the uploader, which straightens them with their frame and hands them to the
        # tracker, the board and the recorder.
        # The tracklets are the camera's, or with the PC detector on the SORT trackers': the tracker gets one source
        for camera in self.cameras:
            camera.add_frame_callback(self.uploader.submit_frame)           # the live path first, the recorder after it
            camera.add_frame_callback(self.recorder.submit_frame)
            camera.add_tracklet_callback(self._on_camera_tracklets)
        for sort_tracker in self.sort_trackers:
            sort_tracker.add_tracklet_callback(self._on_detected_tracklets)
        # What each camera's frames wait for from the first: tracklets with the PC detector on, or live and
        # fed with the camera's model on (a replay's come or not with the recording); the crop step says per image
        # whether it asked poses (`_on_asked`)
        camera_detecting: bool = not replaying and self.settings.setup.camera.cam_0.model_chain != ModelChain.OFF
        for i in range(num_cams):
            self.recorder.expect_tracks(i, tracklets=camera_detecting or self._host_detecting(), poses=True)
        # The tracklets in the straight image: to the tracker, the board, the tracker's update and the recorder
        self.uploader.add_tracklet_callback(self.tracker.submit_cam_tracklets)
        self.uploader.add_tracklet_callback(self.board.set_camera_tracklets)
        self.uploader.add_tracklet_callback(self._on_tracklets)
        self.uploader.add_tracklet_callback(self.recorder.submit_tracklets)

        # The tracker's players to inference; the crop step, on inference's thread, tells the poses asked (to the
        # recorder) and the masks asked (to the inference frame join)
        self.tracker.add_tracklet_callback(self.inference.set_tracklets)
        self.crops.add_asked_callback(self._on_asked)
        self.crops.add_asked_callback(self._on_masks_asked, p.segmentation_crop)

        # POSE PIPELINE — the stages are declared in pose/pipeline.py. Inference's poses drive the frame domain;
        # the render tick drives the output domain (LERP). Every stage's frames
        # go to the board and the sound; the board also reads each stage's window.
        self.pipeline = pipeline.PosePipeline(pipeline_spec(p, self.inference))
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.board.set_frames, stage))
            self.pipeline.add_frames_callback(stage, partial(self.osc_sound.submit_frames, stage))
            self.board.set_window_source(stage, self.pipeline.window(stage))
        self.pipeline.add_frames_callback(Stage.RAW, partial(self._on_pose_frames, Series.POSE_LATENCY_RAW))
        self.pipeline.add_frames_callback(Stage.RAW, self._record_poses)     # the RAW stage's poses, with the video
        self.pipeline.add_frames_callback(Stage.SMOOTH, partial(self._on_pose_frames, Series.POSE_LATENCY_SMOOTH))

        # THE UPLOADER'S HAND-OFFS, in order on its thread: each uploaded image to the inference frame join, the board
        # and the camera's interval, then its snapshot to inference
        self.uploader.add_finished_gpu_image_callback(self.inference_frame_join.submit_image)
        self.uploader.add_finished_gpu_image_callback(self.board.set_camera_image)
        self.uploader.add_finished_gpu_image_callback(self._on_image)
        self.uploader.add_snapshot_callback(self.inference.submit)
        # INFERENCE FRAME JOIN — each uploaded image and its masks, as one frame on the board
        self.segmenter.add_segmentation_callback(self._on_masks)
        self.inference_frame_join.add_frame_callback(self._on_inference_frame)

        # CAMERA HEALTH — the camera's IMU reading and frame rate against the settings file, as pinned indicators
        self.camera_health = CameraHealth(self.settings.setup.camera.cameras, self.settings.setup.camera.camera_health)

        # RENDER
        self.render = LowFlowRender(self.board, self.settings.setup.render, self.settings.flow, self.settings.setup.windows, self.settings.setup.screen_recorder, f'{DATA_PATH}/screen_recordings',
                                            num_cams=len(self.cameras), max_players=max_players)
        self.render.add_exit_callback(self.stop)
        self.render.add_update_callback(self.camera_health.update)

        self.render.add_update_callback(self._update_poses)
        self.render.add_update_callback(self._update_cadence)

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

    def _on_asked(self, timestamp: float, cam_id: int, asked: FrameDict | None) -> None:
        """An image's poses, on inference's thread: the recorder hears whether poses were asked for the image (it was
        cut, and the producer poses it) and whether they come, so a frame without a player, or one not cut, does not
        wait."""
        if self.recorded_poses is not None:
            posing: bool = self.recorded_poses.plays(cam_id)
        else:
            posing = self.camera_poses is not None or self.settings.setup.pose.pose.enabled
        taken: bool = asked is not None and posing
        self.recorder.expect_poses(cam_id, timestamp, taken, taken and bool(asked))

    def _on_masks_asked(self, timestamp: float, cam_id: int, asked: FrameDict | None) -> None:
        """An image's segmentation crops, on inference's thread: the inference frame join hears whether masks
        come for the image, so a frame without a player does not wait."""
        self.inference_frame_join.expect(cam_id, timestamp, bool(asked) and self.settings.setup.pose.segmentation.enabled)

    def _on_masks(self, poses: FrameDict, masks: segmentation.ImageDict) -> None:
        """The segmentation's masks, on its thread, to the inference frame join, one result a camera."""
        self.inference_frame_join.submit(*Masks.by_camera(poses, masks))

    def _record_poses(self, frames: FrameDict) -> None:
        """The RAW stage's poses, on the pose pipeline's thread, to the recorder as they are: their hand-over, stamped
        here; the recorder packs them on its own thread."""
        self.recorder.submit_poses(frames, time.perf_counter())

    def _host_detecting(self) -> bool:
        return self.person_detector is not None

    def _on_camera_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The camera's tracklets (a replay's recorded ones in -sim), on its thread, unless the PC detector is on."""
        if not self._host_detecting():
            self._hand_over_tracklets(cam_tracklets)

    def _on_detected_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The SORT trackers' tracklets, on the detector's thread, while the PC detector is on."""
        if self._host_detecting():
            self._hand_over_tracklets(cam_tracklets)

    def _hand_over_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The tracklets to the uploader, which straightens them for the tracker, the board and the recorder."""
        self.uploader.submit_tracklets(cam_tracklets)

    def _on_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The camera's tracklets have reached the tracker's queue: its update, at their capture time."""
        self.tracker.update(cam_tracklets.timestamp)

    def _on_inference_frame(self, frame: InferenceFrame) -> None:
        self.inference_frame_rate.processed()
        self.board.set_inference_frame(frame)
        now: float = time.perf_counter()        # when the frame reaches the board: the end of the latency
        self.board.set_time_sample(Series.CAPTURE_LATENCY, (now - frame.timestamp) * 1000.0, now)

    def _on_pose_frames(self, series: Series, poses: FrameDict) -> None:
        """A stage's poses as they come out: how long after their capture, and at RAW a set with points counted."""
        if series == Series.POSE_LATENCY_RAW and any(has_points(pose) for pose in poses.values()):
            self.pose_rate.processed()
        if not poses:
            return
        now: float = time.perf_counter()        # when the poses come out of the stage: the end of the latency
        newest: float = max(frame.timestamp for frame in poses.values())
        self.board.set_time_sample(series, (now - newest) * 1000.0, now)

    def _on_timer_sample(self, name: str, time_ms: float, timestamp: float) -> None:
        series: Series | None = TIMER_SERIES.get(name)
        if series is not None:
            self.board.set_time_sample(series, time_ms, timestamp)

    def _update_cadence(self, now: float) -> None:
        """The panel's cadence: the frames the sync hands on, the frames the motion measures, the slowest camera's, the
        pose sets with points, and the drops."""
        cadence = self.settings.setup.cadence
        cadence.inference_frame_fps = round(self.inference_frame_rate.get_rate_average(), 1)
        cadence.inference_frame_min_fps = round(self.inference_frame_rate.get_rate_minimum(), 1)
        rates = list(self.render.motion_rates.values())
        cadence.motion_fps = round(min((rate.get_rate_average() for rate in rates), default=0.0), 1)
        cadence.motion_min_fps = round(min((rate.get_rate_minimum() for rate in rates), default=0.0), 1)
        cadence.pose_fps = round(self.pose_rate.get_rate_average(), 1)
        cadence.pose_min_fps = round(self.pose_rate.get_rate_minimum(), 1)
        cadence.upload_drops = self.uploader.dropped
        cadence.inference_frame_drops = self.board.get_dropped_inference_frames()
        p = self.settings.setup.pose
        cadence.pose_drops = p.inference.dropped + p.pose.dropped + p.camera_poses.dropped + self.pipeline.dropped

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
