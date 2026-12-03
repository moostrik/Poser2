"""The OAK4 bring-up: the real backend on one device for a few seconds, reporting what arrives.

    .venv/Scripts/python scripts/oak4_probe.py [device_id] [-s SECONDS] [--fps FPS] [--resolution P720|P800|P1080|P2160]
        [--link USB|ETHERNET] [--grey] [--mirror] [--view-tilt T]
        [--no-model | --two-models] [--depth NEURAL_288|NEURAL_384|NEURAL_480 | --no-depth]
        [--projector I] [--flood-light I] [--placement PC|CAMERA] [--rotation R]
        [--pose-model RTMPOSE_L|RTMPOSE_M]
        [--app low_flow|deep_flow] [--interval N]
        [--recording FOLDER [--start FRAME] [--swing T] [--image PATH] [--live-sensor] [--live-depth] [--warm-up S]
         [--pc | --node-times]] [--compensation]

Lists the devices depthai sees, opens the first (or the one named) through `Camera` exactly as an
app would, and prints the frame rate, the frame type and size, the tracklets, with their keypoints
under a pose chain, the depth with its alignment and drops, and the readings (exposure readback, tilt and roll from the IMU, the
lens) at the end. With no flags it runs Deep Flow's setup: color at P720 and 60 fps, the detector
alone (`--no-model` leaves it out, `--two-models` runs the pose chain) and depth at
NEURAL_480. A failure names the depthai call, not an app.

With `--recording` the camera is fed the folder's first chunk from its in marker (or `--start`), decoded into memory as
NV12 and handed on at `--fps` with its recorded readings, without its depth: `--warm-up` s, then `--seconds` measured; a
chunk that is shorter plays there and back, so its player never jumps. It
reports the frames sent and back, the drops, the messages with boxes and with keypoints a second, the join's counts and
the latencies, and checks that each frame back is the one sent, stamped with its send, and that the keypoints lie in
their player's box; `--image` writes the last frame with its boxes and keypoints. With `--placement CAMERA` each frame
back, straightened by what it carries (`straight_image`), is held against the frame sent, straightened by its own
reading, which the image then shows beside it; `--swing` adds
this tilt to every second frame, so a frame warped by another's reading shows. With `--two-models` the points of the
compared frames are held against the same model (`--pose-model`) on the PC, with low_flow's settings, on the PC's own
crop of that frame's box with the padding of `--app`.
With `--live-sensor` the color sensor and the IMU run beside the fed chain in one pipeline, with `--live-depth` Neural
Depth at `--depth` (`LiveSensors`). The depth is timed from its own capture, and the gaps in its captures are counted.
With `--pc` the frames the camera hands back, without a model on the camera, go through the PC's stages (`PcChain`),
and each stage's duration and arrival are reported; `--node-times` asks depthai for the time each of the camera's nodes
takes, which slows the pipeline, so its arrivals are not the chain's.

With `--compensation` the camera runs live without models or depth, auto exposure on, and steps the exposure
compensation from −3 to +3; each step's mean brightness, exposure and ISO are reported.
"""

import argparse
import logging
import math
import sys
import time
from collections import deque
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from threading import Thread
from typing import TypedDict, cast

import cv2
import depthai as dai
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.camera import CameraFrame, CameraPoses, CameraResolution, DepthReadings, CameraTracklet, CameraTracklets, ClipFrame, \
    ClipFrameCallback, ClipInfo, ClipInfoCallback, FrameReadings, FrameType, ReprojectionPlacement, \
    Rotation, SourceFrame, TiltCorrection, TrackingStatus, straight_image  # noqa: E402
from modules.camera.oak4 import Camera, CameraLink, CameraPersonDetectorSettings, CameraPoseCropSettings, DepthModel, DepthSettings, ModelChain, Oak4CameraSettings, OakReadings, \
    get_device_list  # noqa: E402
from modules.camera.geometry import MountConfig  # noqa: E402
from modules.camera.oak4 import camera as oak4_camera  # noqa: E402
from modules.camera.oak4.control import DepthControl, Oak4SensorControl  # noqa: E402
from modules.camera.oak4.pipeline import CONFIDENCE_STREAM, DEPTH_STREAM, add_camera, add_depth, add_imu  # noqa: E402
from modules.camera.oak_device import IrLightControl, IrLightSettings, capture_time, clock_offset, has_ir_lights  # noqa: E402
from modules.camera.oak4.slot_join import Joined, SlotJoin  # noqa: E402
from modules.perception import CropExtractor, GpuImage, Perception, PersonDetectorSettings, PersonDetectorModel, \
    PoseDetectorModel, PoseDetectorSettings, ScheduledRunnerSettings, SerialUploader, person, pose  # noqa: E402
from modules.perception.upload.image_upload import nv12_to_rgb  # noqa: E402
from modules.pose import FrameDict, configure_features, decode_simcc, has_points  # noqa: E402
from modules.recording import read_metadata  # noqa: E402
from modules.recording.player.recording_folder import read_in_out  # noqa: E402
from modules.settings import Group, SettingsStore  # noqa: E402
from modules.tracker import PerCamTracker, OcSortTracker  # noqa: E402
from modules.utils import Broadcast, PerformanceTimer, Rect, Waker  # noqa: E402
from scripts.drop_tally import DropTally  # noqa: E402
from modules.video import Hardware, StreamReader  # noqa: E402

logger = logging.getLogger(__name__)
DROPS: DropTally = DropTally()      # the run's drops, per stage

WARM_UP: float = 3.0            # s before the measured stretch, while the models load, unless `--warm-up` says another
RECENT: int = 20                # frames back whose image is kept, for the one drawn
OPEN_WAIT: float = 60.0         # s the camera takes at most to open and be booted
CHECK_EVERY: int = 40           # frames from one frame back compared with the one sent to the next
MIN_SCORE: float = 0.5          # a keypoint scored lower is not expected in its player's box
WORKING_NODES: tuple[str, ...] = ('ImageManip', 'NeuralNetwork', 'DetectionParser', 'ObjectTracker')   # the others wait or send
SAME_PICTURE: float = 3.0       # levels a straightened frame may be off the PC's, on average over its picture, in BGR


class RecordingClips:
    """A `ClipSource`: a stretch of a recording's first chunk, in memory as NV12, its frames handed on at a rate of its
    own with their readings, each with the moment before and after its hand-over; `start` the first frame, None the in
    marker's, `swing` (°) added to every second frame's tilt."""

    def __init__(self, folder: Path, fps: float, seconds: float, start: int | None, swing: float) -> None:
        self.fps: float = fps
        chunk: Path = folder / '0_000.mkv'
        metadata = read_metadata(chunk)
        assert metadata.info is not None, f'{chunk} holds no info'
        self.info: ClipInfo = ClipInfo(0, metadata.info.straightened, metadata.frames[0].readings,
                                       (metadata.info.width, metadata.info.height), metadata.info.intrinsics,
                                       metadata.info.mirror)
        first: int = round(read_in_out(folder)[0] * len(metadata.frames)) if start is None else start
        self.readings: list[FrameReadings | None] = [
            replace(frame.readings, tilt=frame.readings.tilt + swing * (number % 2)) if frame.readings is not None else None
            for number, frame in enumerate(metadata.frames[first:])]
        self.images: list[np.ndarray] = []
        reader = StreamReader(0, FrameType.VIDEO, lambda _c, _t, image, _chunk, _n: self.images.append(image), True,
                              Hardware.iGPU, fps=1000.0, nv12=True)
        reader.load(str(chunk), 0, first, first + round(seconds * fps))
        while not reader.is_loaded():
            time.sleep(0.01)
        reader.play()
        while reader.is_playing():
            time.sleep(0.01)
        reader.join()
        found, wanted = len(self.images), round(seconds * fps)
        logger.info(f'{found} frames of {folder.name} in memory, from frame {first}')
        if found < wanted:
            order: list[int] = list(range(found)) + list(range(found - 2, 0, -1))
            picks: list[int] = [order[number % len(order)] for number in range(wanted)]
            self.images, self.readings = [self.images[n] for n in picks], [self.readings[n] for n in picks]
            logger.info(f'played there and back, {wanted} frames')
        self.sent: list[tuple[float, float]] = []       # each frame's moments before and after its hand-over, by number
        self._frame_callbacks: Broadcast[[ClipFrame]] = Broadcast(name='probe frame')
        self._info_callbacks: Broadcast[[ClipInfo]] = Broadcast(name='probe info')
        self._waker: Waker = Waker()
        self._stopped: bool = False
        self._thread: Thread = Thread(target=self._run, daemon=True)

    def add_frame_callback(self, callback: ClipFrameCallback) -> None:
        self._frame_callbacks.add_callback(callback)

    def add_info_callback(self, callback: ClipInfoCallback) -> None:
        self._info_callbacks.add_callback(callback)

    def hand_info(self) -> None:
        self._info_callbacks(self.info)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stopped = True
        self._waker.set()
        if self._thread.is_alive():
            self._thread.join(2.0)
        self._waker.close()

    @property
    def done(self) -> bool:
        return len(self.sent) == len(self.images)

    def _run(self) -> None:
        start: float = time.perf_counter()
        for number, image in enumerate(self.images):
            self._waker.wait(start + number / self.fps)
            if self._stopped:
                return
            before: float = time.perf_counter()
            self._frame_callbacks(ClipFrame(0, FrameType.VIDEO, image, None, None, None, self.readings[number], SourceFrame(0, number)))
            self.sent.append((before, time.perf_counter()))


class StraightOnPc:
    """Each frame sent as the PC straightens it, through the camera's own tilt correction."""

    def __init__(self, clips: RecordingClips, camera: Camera) -> None:
        self._clips: RecordingClips = clips
        settings = camera.settings
        assert clips.info.size is not None
        correction = TiltCorrection(settings.tilt_correction, settings.view_tilt, int(settings.rotation), settings.projection)
        correction.update(math.nan, math.nan, clips.info.intrinsics, clips.info.size)
        self.reprojections = []
        for readings in clips.readings[:len(clips.images)]:     # in order, as a reading within TILT_STEP keeps the last's
            correction.update(readings.tilt if readings is not None else math.nan,
                              readings.roll if readings is not None else math.nan, clips.info.intrinsics, clips.info.size)
            self.reprojections.append(correction.reprojection)

    def image(self, number: int) -> np.ndarray:
        return self._straight(self._clips.images[number], number)

    def off(self, frame: CameraFrame, number: int) -> float:
        """How far the frame is off the PC's, on average over the picture, in BGR levels; infinite at another size."""
        straight: np.ndarray = self.image(number)
        if straight.shape != frame.image.shape:
            return math.inf
        rows: int = straight.shape[0] * 2 // 3
        picture = cv2.erode(self._straight(np.full_like(self._clips.images[number], 255), number)[:rows], np.ones((5, 5), np.uint8)) == 255
        on_pc, on_camera = [cv2.cvtColor(image, cv2.COLOR_YUV2BGR_NV12).astype(np.int16) for image in (straight, frame.image)]
        return float(np.abs(on_pc - on_camera)[picture].mean())

    def _straight(self, image: np.ndarray, number: int) -> np.ndarray:
        return straight_image(CameraFrame(0, FrameType.VIDEO, image, 0.0, nv12=True, mirror=self._clips.info.mirror,
                                          reprojection=self.reprojections[number], straightened=False))


def spread(values: list[float]) -> str:
    """Durations (s) as their median, p95 and largest in ms."""
    if not values:
        return 'none'
    ms = np.asarray(values) * 1000.0
    return f'median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}, max {ms.max():.1f} ms'


class ChainOutputs:
    """The two-model chain's tracklets and poses as the camera hands them on, by their frame's stamp, and their latencies:
    the boxes' from the stamp to the join with the slots, the poses' to their callback, of the frames with a player."""

    def __init__(self, camera: Camera, join: SlotJoin) -> None:
        self.boxes: list[tuple[float, float]] = []
        self.pose_times: list[tuple[float, float]] = []
        self.tracklets: dict[float, list[CameraTracklet]] = {}
        self.poses: dict[float, dict[int, np.ndarray]] = {}         # each slot's points
        put_tracklets = join.put_tracklets

        def on_tracklets(seq: int, timestamp: float, tracklets: list[CameraTracklet]) -> list[Joined]:
            if tracklets:
                self.boxes.append((timestamp, time.perf_counter() - timestamp))
            return put_tracklets(seq, timestamp, tracklets)

        join.put_tracklets = on_tracklets
        camera.add_tracklet_callback(lambda message: self.tracklets.update({message.timestamp: message.tracklets}))
        camera.add_poses_callback(self._on_poses)

    def _on_poses(self, message: CameraPoses) -> None:
        self.poses[message.timestamp] = {pose.track_id: pose.keypoints for pose in message.poses}
        if message.poses:
            self.pose_times.append((message.timestamp, time.perf_counter() - message.timestamp))

    def posed(self, stamp: float) -> list[tuple[CameraTracklet, np.ndarray]]:
        """The tracklets of the frame stamped `stamp` that have points, with them."""
        poses: dict[int, np.ndarray] = self.poses.get(stamp, {})
        return [(t, poses[t.track_id]) for t in self.tracklets.get(stamp, []) if t.track_id is not None and t.track_id in poses]

    def lacking(self, since: float) -> tuple[int, int]:
        """The tracklets since `since` of a player found in their frame that have no points: those of a frame whose
        poses never came, and those without a crop, as the player was not in the last tracklets."""
        lost: int = 0
        uncropped: int = 0
        for stamp, tracklets in self.tracklets.items():
            found = [t for t in tracklets if t.status in (TrackingStatus.NEW, TrackingStatus.TRACKED)]
            if stamp < since:
                continue
            if stamp not in self.poses:
                lost += len(found)
            else:
                uncropped += sum(t.track_id not in self.poses[stamp] for t in found)
        return lost, uncropped

    def unposed(self, since: float) -> tuple[int, int]:
        """The frames since `since` with a player found, and those of them without a pose."""
        found: list[float] = [stamp for stamp, tracklets in self.tracklets.items() if stamp >= since
                              and any(t.status in (TrackingStatus.NEW, TrackingStatus.TRACKED) for t in tracklets)]
        return len(found), sum(not any(np.isfinite(points).any() for points in self.poses.get(stamp, {}).values()) for stamp in found)


def app_setup(app: str, interval: int | None):
    """The setup settings of `app`, from its startup settings file, with, where given, this interval of the PC's pose
    model."""
    settings = import_module(f'apps.{app}.settings').Settings()
    SettingsStore(ROOT / f'apps/{app}/data/settings', 'settings').load_startup(settings)
    settings.initialize()
    if interval is not None:
        settings.setup.perception.pose_detector_runner.interval = interval
    return settings.setup


class PcModelSettings(TypedDict):
    """The PC's two models' settings, each model's own and its runner's, and the pose model."""
    detector: PersonDetectorSettings
    detector_runner: ScheduledRunnerSettings
    model: PoseDetectorModel
    pose: PoseDetectorSettings
    pose_runner: ScheduledRunnerSettings


def pc_model_settings(app: str, setup, pose_model: PoseDetectorModel) -> PcModelSettings:
    """The PC's models of `app`, of its `setup`; low_flow's for deep_flow, which has none."""
    if app == 'deep_flow':
        setup = app_setup('low_flow', None)
    perception = setup.perception
    return PcModelSettings(detector=perception.person_detector, detector_runner=perception.person_detector_runner,
                           model=pose_model, pose=perception.pose_detector, pose_runner=perception.pose_detector_runner)


class ChainSettings(TypedDict):
    """What a model chain runs by, as the camera takes it: the app's camera detector and pose crop settings and its
    `max_players`."""
    detector: CameraPersonDetectorSettings
    crop: CameraPoseCropSettings
    max_players: int


def chain_settings(setup) -> ChainSettings:
    perception = setup.perception
    return ChainSettings(detector=perception.camera_person_detector, crop=perception.camera_pose_crop,
                         max_players=setup.max_players)


class PcChain:
    """The PC's stages on the camera's frames, as the app's `main.py` wires them: the uploader, the person detector, the
    tracker, the crop and the pose model, without its other stages and its render. Each stage's samples and arrivals."""

    def __init__(self, camera: Camera, setup, models: PcModelSettings) -> None:
        poses = setup.perception
        configure_features(setup.max_players)
        self._samples: dict[str, list[tuple[float, float]]] = {}        # by timer: when it was added and its time (s)
        self._arrivals: dict[str, list[tuple[float, float]]] = {}       # by stage: the frame's stamp and its latency (s)
        self._kernels: list[tuple[float, torch.cuda.Event, torch.cuda.Event]] = []
        self._interval: int = models['pose_runner'].interval
        self.detector = person.PersonDetector(PersonDetectorModel.YOLO26N, models['detector'], models['detector_runner'])
        self.oc_sort = OcSortTracker(0)
        self.tracker = PerCamTracker(poses.tracker,1, setup.max_players)
        self.uploader = SerialUploader()
        self.poses = pose.PoseDetector(models['model'], models['pose'], models['pose_runner'], setup.max_players)
        self.crops = CropExtractor((models['pose'], self.poses.card.width, self.poses.card.height, self.poses), max_players=setup.max_players)
        self.perception = Perception(setup.max_players, self.crops, self.poses, self.detector)
        self._stages = (self.detector, self.poses, self.perception, self.tracker, self.uploader)

        camera.add_frame_callback(self.uploader.submit_frame)
        self.detector.add_detection_callback(lambda found: self._arrived('YOLO', found.timestamp) if found.boxes else None)
        self.detector.add_detection_callback(self.oc_sort.submit_detection)
        self.oc_sort.add_tracklet_callback(self.uploader.submit_tracklets)
        self.uploader.add_tracklet_callback(self.tracker.submit_cam_tracklets)
        self.uploader.add_tracklet_callback(lambda tracklets: self.tracker.update(tracklets.timestamp))
        self.tracker.add_tracklet_callback(self.perception.set_tracklets)
        self.crops.add_set_callback(self.poses.submit)
        self.poses.add_pose_set_callback(self.crops.set_last_poses)
        self.uploader.add_finished_gpu_image_callback(self._on_image)
        self.uploader.add_snapshot_callback(self.perception.submit)
        self.poses.add_pose_set_callback(self._on_poses)
        upload, process = self.uploader._image_upload._upload_kernel, self.crops.process

        def on_upload(gpu: torch.Tensor, frames: list[CameraFrame], stream: torch.cuda.Stream) -> list[torch.Tensor]:
            before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            before.record(stream)
            images = upload(gpu, frames, stream)
            after.record(stream)
            self._kernels.append((frames[0].timestamp, before, after))
            return images

        def on_crops(frames: FrameDict, snapshot, lost=None, index=0, births=None) -> None:
            start: float = time.perf_counter()
            process(frames, snapshot, lost, index, births)
            if frames:
                self._on_sample('Crop', (time.perf_counter() - start) * 1000.0, time.perf_counter())
        self.uploader._image_upload._upload_kernel = on_upload
        self.crops.process = on_crops

    def _arrived(self, stage: str, timestamp: float) -> None:
        self._arrivals.setdefault(stage, []).append((timestamp, time.perf_counter() - timestamp))

    def _on_image(self, image: GpuImage) -> None:
        self._arrived('warp', image.timestamp)

    def _on_poses(self, poses: FrameDict, timestamps: dict[int, float]) -> None:
        if any(has_points(each) for each in poses.values()):
            self._arrived('pose', timestamps[0])

    def _on_sample(self, name: str, time_ms: float, timestamp: float) -> None:
        self._samples.setdefault(name, []).append((timestamp, time_ms / 1000.0))

    def start(self) -> None:
        PerformanceTimer.add_sample_callback(self._on_sample)
        for stage in self._stages:
            stage.start()

    def stop(self) -> None:
        PerformanceTimer.remove_sample_callback(self._on_sample)
        for stage in reversed(self._stages):
            stage.stop()

    def report(self, since: float) -> None:
        """Each stage's durations and arrivals of the frames sent from `since`."""
        logger.info(f'RESULT PC: the pose model on one frame in {self._interval}; dropped: '
                    f'{", ".join(f"{stage} {count}" for stage, count in DROPS.counts.items()) or "none"}; '
                    f'no render and no segmentation beside it')
        warps: list[float] = [before.elapsed_time(after) / 1000.0 for stamp, before, after in self._kernels if stamp >= since]
        logger.info(f'RESULT PC duration warp kernel on the GPU ({len(warps)}): {spread(warps)}')
        for name, samples in sorted(self._samples.items()):
            late: list[float] = [each for stamp, each in samples if stamp >= since]
            logger.info(f'RESULT PC duration {name} ({len(late)}): {spread(late)}')
        for stage in ('warp', 'YOLO', 'pose'):
            late = [each for stamp, each in self._arrivals.get(stage, []) if stamp >= since]
            logger.info(f'RESULT PC arrival {stage} ({len(late)} frames): {spread(late)}')


class NodeTimes:
    """The time each of the camera's nodes takes per message, as depthai's pipeline debugging gives it: its main loop
    less its waits for input and its sends."""

    def __init__(self) -> None:
        self._times: dict[tuple[int, str], list[float]] = {}
        self._pipeline: dai.Pipeline | None = None
        made = dai.Pipeline

        def debugged(device: dai.Device) -> dai.Pipeline:
            self._pipeline = made(device)
            self._pipeline.enablePipelineDebugging(True)
            return self._pipeline
        setattr(dai, 'Pipeline', debugged)      # the camera makes its pipeline by this name

    def read(self) -> None:
        """One reading of the nodes' recent medians."""
        assert self._pipeline is not None
        names: dict[int, str] = {node.id: node.getName() for node in self._pipeline.getAllNodes()}
        for key, state in self._pipeline.getPipelineState().nodes().detailed().nodeStates.items():
            if not state.mainLoopTiming.isValid():
                continue
            loop, waits, sends = [timing.durationStats.medianMicrosRecent / 1e6 if timing.isValid() else 0.0
                                  for timing in (state.mainLoopTiming, state.inputsGetTiming, state.outputsSendTiming)]
            self._times.setdefault((key, names.get(key, '?')), []).append(loop - waits - sends)

    def report(self) -> None:
        """The median of the readings; depthai gives no p95, and the medians' spread is not the messages'."""
        for (key, name), values in sorted(self._times.items()):
            if name.startswith(WORKING_NODES):
                logger.info(f'RESULT node {key} {name}: {np.median(values) * 1000.0:.1f} ms, the median of '
                            f'{len(values)} recent medians')


SENSOR_COUNTER: str = """
import time
count, since = 0, time.monotonic()
while True:
    node.inputs['frames'].get()
    count += 1
    now = time.monotonic()
    if now - since >= 1.0:
        counted = Buffer()
        counted.setData(str(count / (now - since)).encode())
        node.outputs['rate'].send(counted)
        count, since = 0, now
"""


class LiveSensors:
    """The sensors running beside the fed chain, in its pipeline, at the feed's rate, as the app's settings file asks for
    them (the frame size, controls, depth filters and IR lights): with `color` the color sensor and the IMU, with
    `depth_model` Neural Depth and its IR lights. The color frames are counted on the camera and go no further, as a
    live chain takes one source of frames; the IMU and the depth come to the PC as live, the depth with no color to pair
    with."""

    def __init__(self, settings: Oak4CameraSettings, live, color: bool, depth_model: DepthModel | None) -> None:
        """`live`: the app's camera settings."""
        self._settings: Oak4CameraSettings = settings
        self._live = live
        self._color: bool = color
        self._depth_model: DepthModel | None = depth_model
        self._colors: list[float] = []                          # the color frames a second, one a second
        self._imus: list[tuple[float, int]] = []                # each IMU message's arrival and its samples
        self._depths: list[tuple[float, float]] = []            # each depth's capture and its arrival
        self._clock_offset: float = clock_offset()
        self._queues: list[dai.MessageQueue] = []               # kept, as a queue ends with its object
        self._controls: list[Oak4SensorControl | DepthControl | IrLightControl] = []
        build = oak4_camera.build_pipeline

        def with_sensor(pipeline: dai.Pipeline, *args, **options):
            outputs = build(pipeline, *args, **options)
            self._add(pipeline)
            return outputs
        setattr(oak4_camera, 'build_pipeline', with_sensor)     # the camera builds its pipeline by this name

    def _add(self, pipeline: dai.Pipeline) -> None:
        self._clock_offset = clock_offset()
        if self._color:
            self._add_color(pipeline)
        if self._depth_model is not None:
            depth, config = add_depth(pipeline, self._settings.fps, self._depth_model)
            self._read(depth, self._on_depth)
            self._controls.append(DepthControl(self._live.depth, config.createInputQueue()))
            device: dai.Device = pipeline.getDefaultDevice()    # pyright: ignore[reportCallIssue]  (the stub has no self)
            if has_ir_lights(device):                           # the lights come with the depth
                self._controls.append(IrLightControl(self._live.ir_lights, device))

    def _add_color(self, pipeline: dai.Pipeline) -> None:
        live = self._live
        frames, control = add_camera(pipeline, self._settings.fps, live.color, live.resolution, MountConfig(
            rotation=int(live.rotation), mirror=live.mirror, fov=live.fov, projection=live.projection, view_tilt=live.view_tilt,
            tilt=live.view_tilt), frame_height=live.frame_height)
        counter: dai.node.Script = pipeline.create(dai.node.Script)
        counter.setScript(SENSOR_COUNTER)
        frames.link(counter.inputs['frames'])
        self._read(counter.outputs['rate'], self._on_rate)
        self._read(add_imu(pipeline), self._on_imu)
        self._controls.append(Oak4SensorControl(live.sensor, live.color_sensor, control.createInputQueue()))

    def _read(self, output: dai.Node.Output, callback) -> None:
        queue: dai.MessageQueue = output.createOutputQueue(maxSize=4, blocking=False)
        queue.addCallback(callback)
        self._queues.append(queue)

    def _on_rate(self, name: str, message: dai.Buffer) -> None:
        self._colors.append(float(bytes(message.getData()).decode()))

    def _on_imu(self, name: str, message: dai.IMUData) -> None:
        self._imus.append((time.perf_counter(), len(message.packets)))

    def _on_depth(self, name: str, group: dai.MessageGroup) -> None:
        arrival: float = time.perf_counter()
        message: dai.ImgFrame = cast(dai.ImgFrame, group[DEPTH_STREAM])
        self._depths.append((capture_time(message, self._clock_offset), arrival))
        for stream in (DEPTH_STREAM, CONFIDENCE_STREAM):        # copied as `DepthFrames` hands it on
            cast(dai.ImgFrame, group[stream]).getFrame().copy()

    def stop(self) -> None:
        for control in self._controls:
            control.close()

    def report(self, since: float, span: float) -> None:
        """What the sensors gave in the `span` from `since`."""
        if self._depth_model is not None:
            depths: list[tuple[float, float]] = sorted(each for each in self._depths if since <= each[0] < since + span)
            gaps: np.ndarray = np.diff([stamp for stamp, _ in depths]) * self._settings.fps
            missing: int = int((np.round(gaps) - 1).clip(0).sum())
            edges: str = f', the first {depths[0][0] - since:.3f} s in, the last {since + span - depths[-1][0]:.3f} s before the end' if depths else ''
            logger.info(f'RESULT depth {self._depth_model.name}: {len(depths)} in {span:.1f} s, {missing} missing by stamp{edges}')
            logger.info(f'RESULT depth arrival: {spread([arrival - stamp for stamp, arrival in depths])}')
        if not self._color:
            return
        samples: int = sum(count for arrival, count in self._imus if since <= arrival < since + span)
        colors: list[float] = self._colors[-max(1, round(span)):]
        logger.info(f'RESULT sensor: color {np.median(colors) if colors else 0.0:.1f}/s, lowest {min(colors, default=0.0):.1f}; IMU {samples / span:.0f}/s')


class PointsOnPc:
    """The PC's pose model, with the crop's padding of the app's settings file, on the PC's own crop of a box."""

    def __init__(self, crop_settings: CameraPoseCropSettings, models: PcModelSettings, max_players: int) -> None:
        self._padding: float = crop_settings.padding
        self._size: tuple[int, int] = models['model'].card.width, models['model'].card.height
        self._model = pose.PoseDetector(models['model'], models['pose'], models['pose_runner'], max_players)
        self._model.runner.prepare()

    def points(self, image: np.ndarray, box: Rect) -> np.ndarray:
        """The points (17, 3) of the player in `box` of the NV12 `image`: x and y normalized to it, and the score."""
        rows, width = image.shape[0] * 2 // 3, image.shape[1]
        gpu: torch.Tensor = torch.from_numpy(image).cuda()
        rgb: torch.Tensor = nv12_to_rgb(gpu[:rows], gpu[rows:]).to(dtype=torch.float16)
        rect: Rect = box.zoom(1.0 + self._padding)
        model_width, model_height = self._size
        roi: Rect = CropExtractor._roi(model_width, model_height, rect, width, rows)
        crop: torch.Tensor = CropExtractor._crop(model_width, model_height, rgb, roi)
        torch.cuda.current_stream().synchronize()
        simcc = self._model._infer([crop], None)
        points, scores = decode_simcc(*simcc)
        x = (roi.x + points[0, :, 0] / model_width * roi.width) / width
        y = (roi.y + points[0, :, 1] / model_height * roi.height) / rows
        return np.stack([x, y, scores[0]], axis=1)


def report_points(frames: list[tuple[CameraFrame, int]], outputs: ChainOutputs, setup, models: PcModelSettings) -> None:
    """The camera's points of `frames` against those of the same model on the PC, in % of the box's height."""
    on_pc = PointsOnPc(setup.perception.camera_pose_crop, models, setup.max_players)
    off: list[float] = []
    compared: int = 0
    invalid: int = 0
    only_pc: int = 0
    only_camera: int = 0
    for frame, number in frames:
        for tracklet, points in outputs.posed(frame.timestamp):
            box: Rect = tracklet.roi
            compared += 1
            invalid += int(not np.isfinite(points).all())
            height: int = frame.image.shape[0] * 2 // 3
            size = np.array([frame.image.shape[1], height], np.float32)
            reference: np.ndarray = on_pc.points(frame.image, box)
            both = (points[:, 2] >= MIN_SCORE) & (reference[:, 2] >= MIN_SCORE)
            only_pc += int(((reference[:, 2] >= MIN_SCORE) & ~both).sum())
            only_camera += int(((points[:, 2] >= MIN_SCORE) & ~both).sum())
            apart = np.linalg.norm((points[both, :2] - reference[both, :2]) * size, axis=1) / (box.height * height) * 100.0
            off.extend(float(value) for value in apart)
            logger.info(f'points of frame {number}: {both.sum()} on both, off by {np.median(apart) if len(apart) else math.nan:.2f} % at the median, '
                        f'scores {points[:, 2].mean():.2f} on the camera, {reference[:, 2].mean():.2f} on the PC')
    logger.info(f'RESULT points: {compared} players in {len(frames)} frames compared, {invalid} with NaN; {len(off)} points scored {MIN_SCORE} or more '
                f'on both, {only_pc} on the PC alone, {only_camera} on the camera alone'
                + (f'; off by {np.median(off):.2f} % of the box\'s height at the median, p95 {np.percentile(off, 95):.2f}, '
                   f'max {max(off):.2f}' if off else ''))


def points_in_box(roi: Rect, keypoints: np.ndarray) -> tuple[int, int]:
    """The keypoints scored `MIN_SCORE` or more: how many lie in the box, a tenth of it wider on each side, and how
    many there are."""
    points: np.ndarray = keypoints[keypoints[:, 2] >= MIN_SCORE]
    inside = ((points[:, 0] >= roi.x - 0.1 * roi.width) & (points[:, 0] <= roi.x + 1.1 * roi.width)
              & (points[:, 1] >= roi.y - 0.1 * roi.height) & (points[:, 1] <= roi.y + 1.1 * roi.height))
    return int(inside.sum()), len(points)


def draw(frame: CameraFrame, message: CameraTracklets, poses: dict[int, np.ndarray], path: str, beside: np.ndarray | None = None) -> None:
    """The frame with the boxes of its message and each slot's points, as an image file, `beside` (NV12) next to it."""
    image: np.ndarray = cv2.cvtColor(frame.image, cv2.COLOR_YUV2BGR_NV12)
    height, width = image.shape[:2]
    for tracklet in message.tracklets:
        roi = tracklet.roi
        cv2.rectangle(image, (round(roi.x * width), round(roi.y * height)),
                      (round((roi.x + roi.width) * width), round((roi.y + roi.height) * height)), (0, 255, 0), 2)
    for points in poses.values():
        for x, y, score in points:
            cv2.circle(image, (round(float(x) * width), round(float(y) * height)), 5,
                       (0, 0, 255) if score >= MIN_SCORE else (255, 128, 0), -1)
    if beside is not None:
        image = np.hstack([image, cv2.cvtColor(beside, cv2.COLOR_YUV2BGR_NV12)])
    cv2.imwrite(path, image)


class ProbeReadings(DepthReadings, OakReadings):
    """An OAK4's readings and its depth's."""


class ProbeCameraSettings(Oak4CameraSettings):
    """The camera under test, with a depth to read and the IR lights it sees by."""
    ir_lights: Group[IrLightSettings] = Group(IrLightSettings)
    readings:  Group[ProbeReadings]   = Group(ProbeReadings)


def probe_recording(settings: Oak4CameraSettings, model_chain: ModelChain, placement: ReprojectionPlacement, setup, models: PcModelSettings, folder: Path, warm_up: float, seconds: float, image: str, start: int | None,
                    swing: float, with_pc: bool = False, node_times: bool = False, sensors: LiveSensors | None = None) -> int:
    """The camera fed `folder`, its chain by the app's `setup`: `warm_up` s, then `seconds` measured and reported;
    `with_pc`, the PC's stages on its frames; `sensors`, the sensors running beside."""
    nodes: NodeTimes | None = NodeTimes() if node_times else None
    clips = RecordingClips(folder, settings.fps, warm_up + seconds, start, swing)
    camera = Camera(settings, clips=clips, model_chain=model_chain, reprojection_placement=placement,
                    **chain_settings(setup))
    frames: list[tuple[CameraFrame, bool]] = []         # each with whether its image was compared and differed, without its image
    recent: deque[CameraFrame] = deque(maxlen=RECENT)   # the last ones with theirs
    straight: list[tuple[CameraFrame, int]] = []        # the ones straightened after the run, to hold against the PC's
    messages: list[CameraTracklets] = []
    handed: list[tuple[float, float]] = []              # each frame's stamp, and from its arrival to here: the copy out of its message
    outputs: ChainOutputs | None = ChainOutputs(camera, camera.slot_join) if camera.slot_join is not None else None

    def on_frame(frame: CameraFrame) -> None:
        if frame.arrival is not None:
            handed.append((frame.timestamp, time.perf_counter() - frame.arrival))
        source: SourceFrame | None = frame.source_frame
        checked: bool = source is not None and source.number % (CHECK_EVERY + 1) == 0     # an odd step: every swing's
        if camera.warps and source is not None and checked:
            straight.append((frame, source.number))
        differs: bool = source is None or (checked and not np.array_equal(frame.image, clips.images[source.number]))
        frames.append((replace(frame, image=frame.image[:0]), differs))
        recent.append(frame)
    camera.add_frame_callback(on_frame)
    camera.add_tracklet_callback(messages.append)
    chain: PcChain | None = PcChain(camera, setup, models) if with_pc else None
    link: str = ''
    dropped: int = 0
    dropped_crops: int = 0
    dropped_poses: int = 0
    if chain is not None:
        chain.start()
    camera.start()
    try:
        clips.hand_info()
        deadline: float = time.perf_counter() + OPEN_WAIT
        while not camera.running and camera.is_alive() and time.perf_counter() < deadline:
            time.sleep(0.05)
        if not camera.running:
            logger.error('the camera did not open')
            return 1
        link = settings.readings.link
        load: list[float] = []
        clips.start()
        deadline = time.perf_counter() + 2.0 * (warm_up + seconds)
        while not clips.done and camera.is_alive() and time.perf_counter() < deadline:
            time.sleep(0.5)
            camera.update(time.perf_counter())
            if len(clips.sent) >= warm_up * settings.fps:
                load.append(settings.readings.cpu)
                if nodes is not None:
                    nodes.read()
            logger.info(f'sent {len(clips.sent)}, back {len(frames)}, {settings.readings.video_fps:.1f} fps, '
                        f'{len(messages)} tracklet messages, {settings.readings.tracker_fps:.1f}/s, '
                        f'cpu {settings.readings.cpu:.0f} %, {settings.readings.temperature:.0f} C')
        time.sleep(0.5)                                 # what is on its way
        dropped, dropped_crops = camera.clip_drops.total, camera.crop_drops.total
        dropped_poses = camera.pose_drops.total
    finally:
        clips.stop()
        if sensors is not None:
            sensors.stop()
        camera.stop()
        camera.join(5.0)
        if chain is not None:
            chain.stop()
    if not frames:
        logger.error('no frame came back')
        return 1

    warm: int = round(warm_up * settings.fps)          # the first frame measured
    span: float = clips.sent[-1][0] - clips.sent[warm][0] + 1.0 / settings.fps     # each measured frame with its period
    since: float = clips.sent[warm][0]
    back = [(frame, frame.source_frame.number) for frame, _ in frames if frame.source_frame is not None]
    measured = [(frame, number) for frame, number in back if number >= warm]
    late = [message for message in messages if message.timestamp >= since]
    boxed = [message for message in late if message.tracklets]
    pointed = [message for message in boxed if outputs is not None and outputs.posed(message.timestamp)]
    logger.info(f'RESULT {model_chain.name} on {folder.name}, {placement.name}, link {link}, '
                f'{span:.1f} s measured after {warm_up:.0f} s, cpu {sum(load) / len(load):.0f} %, highest {max(load):.0f} %')
    logger.info(f'RESULT sent {len(clips.sent)}, {(len(clips.sent) - warm) / span:.2f}/s; back {len(frames)}, '
                f'{len(measured) / span:.2f}/s; dropped: clips {dropped}, crops {dropped_crops}, poses {dropped_poses}')
    logger.info(f'RESULT messages {len(late) / span:.2f}/s, with boxes {len(boxed) / span:.2f}/s, with keypoints {len(pointed) / span:.2f}/s')
    logger.info(f'RESULT send to arrival: frames {spread([f.arrival - f.timestamp for f, _ in measured if f.arrival is not None])}; '
                f'messages {spread([m.arrival - m.timestamp for m in late if m.arrival is not None])}')
    boxes: list[float] = [m.arrival - m.timestamp for m in boxed if m.arrival is not None]
    keypoints: list[float] = []
    if outputs is not None:
        boxes, keypoints = [[s for stamp, s in times if stamp >= since] for times in (outputs.boxes, outputs.pose_times)]
    logger.info(f'RESULT stage frame: {spread([f.arrival - f.timestamp for f, _ in measured if f.arrival is not None])}')
    logger.info(f'RESULT stage YOLO boxes ({len(boxes)} frames): {spread(boxes)}')
    logger.info(f'RESULT stage pose keypoints ({len(keypoints)} frames): {spread(keypoints)}')
    logger.info(f'RESULT stage copy out of the message: {spread([s for stamp, s in handed if stamp >= since])}')
    if sensors is not None:
        sensors.report(since, span)
    if chain is not None:
        chain.report(since)
    if nodes is not None:
        nodes.report()
    if camera.slot_join is not None:
        logger.info(f'RESULT slot join: {camera.slot_join.joined} joined, {camera.tracklet_drops.total} dropped')
    off = [frame.timestamp - clips.sent[number][0] for frame, number in back
           if not clips.sent[number][0] - 0.001 <= frame.timestamp <= clips.sent[number][1] + 0.001]
    logger.info(f'RESULT stamps: {len(back) - len(off)} of {len(back)} frames stamped with their send'
                + (f', the others off by {min(off) * 1000:.2f} to {max(off) * 1000:.2f} ms' if off else ''))
    stamps: set[float] = {frame.timestamp for frame, _ in frames}
    logger.info(f'RESULT messages with the stamp of a frame back: {sum(m.timestamp in stamps for m in messages)} of {len(messages)}')
    logger.info(f'RESULT numbers: {sum(b[1] > a[1] for a, b in zip(back, back[1:]))} of {len(back) - 1} rise; '
                f'{sum(differs for _, differs in frames)} frames back differ from the frame sent, one in {CHECK_EVERY + 1} compared')
    on_pc = StraightOnPc(clips, camera)
    straight = [(replace(frame, image=straight_image(frame)), number) for frame, number in straight]   # as their points are
    if straight:
        offs: list[float] = [on_pc.off(frame, number) for frame, number in straight]
        tilts: set[str] = {f'{reprojection.tilt:.1f}' for reprojection in on_pc.reprojections if reprojection is not None}
        logger.info(f'RESULT straightened: {sum(off <= SAME_PICTURE for off in offs)} of {len(offs)} frames compared are the PC\'s, '
                    f'the colors off by {np.median(offs):.2f} at the median, {max(offs):.2f} at most; tilts {sorted(tilts)[:8]}')
    if outputs is not None:
        counts = [points_in_box(t.roi, points) for message in pointed for t, points in outputs.posed(message.timestamp)]
        logger.info(f'RESULT keypoints scored {MIN_SCORE} or more in their box: {sum(i for i, _ in counts)} of {sum(n for _, n in counts)}')
        lost, uncropped = outputs.lacking(since)
        logger.info(f'RESULT tracklets without keypoints: {lost} whose frame\'s never came, {uncropped} without a crop')
        found, unposed = outputs.unposed(since)
        logger.info(f'RESULT frames with a player found {found}, of those {unposed} without a pose')
        report_points(straight, outputs, setup, models)
    by_stamp: dict[float, CameraFrame] = {frame.timestamp: frame for frame in recent}
    shown = [message for message in pointed or boxed if message.timestamp in by_stamp]
    if image and shown:
        frame: CameraFrame = by_stamp[shown[-1].timestamp]
        beside: np.ndarray | None = on_pc.image(frame.source_frame.number) if camera.warps and frame.source_frame is not None else None
        draw(replace(frame, image=straight_image(frame)) if camera.warps else frame, shown[-1], outputs.poses.get(frame.timestamp, {}) if outputs is not None else {}, image, beside)
    elif image and straight:                            # nobody in it: the last one compared
        draw(straight[-1][0], CameraTracklets(0, 0.0, [], straightened=True), {}, image, on_pc.image(straight[-1][1]))
    return 0


COMPENSATION_STEPS: tuple[int, ...] = (0, -3, -2, -1, 0, 1, 2, 3)     # the first settles auto exposure
COMPENSATION_STEP: float = 3.5  # s auto exposure has at each step


def mean_brightness(frame: CameraFrame) -> float:
    """The mean luma (0–255) of a frame: its Y plane, or its grey image."""
    image: np.ndarray = frame.image
    if frame.nv12:
        return float(image[:image.shape[0] * 2 // 3].mean())
    return float((cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image).mean())


def probe_compensation(settings: Oak4CameraSettings, setup) -> int:
    """Auto exposure on, compensation stepped through `COMPENSATION_STEPS`, `COMPENSATION_STEP` s each, without models
    or depth: each step's mean brightness, exposure and ISO at its end."""
    settings.sensor.auto_exposure = True
    settings.sensor.exposure_compensation = COMPENSATION_STEPS[0]
    last: deque[CameraFrame] = deque(maxlen=1)
    camera = Camera(settings, depth_model=DepthModel.OFF, model_chain=ModelChain.OFF,
                    reprojection_placement=ReprojectionPlacement.PC, **chain_settings(setup))
    camera.add_frame_callback(lambda frame: last.append(frame) if frame.kind == FrameType.VIDEO else None)
    rows: list[tuple[int, float, int, int]] = []
    camera.start()
    try:
        deadline: float = time.perf_counter() + OPEN_WAIT
        while not camera.running and camera.is_alive() and time.perf_counter() < deadline:
            time.sleep(0.05)
        if not camera.running:
            logger.error('the camera did not open')
            return 1
        for step in COMPENSATION_STEPS:
            settings.sensor.exposure_compensation = step
            time.sleep(COMPENSATION_STEP)
            camera.update(time.perf_counter())
            if not last:
                logger.error('no frame arrived')
                return 1
            rows.append((step, mean_brightness(last[-1]), settings.sensor.exposure_used, settings.sensor.iso_used))
            logger.info(f'compensation {step:+d}: brightness {rows[-1][1]:.1f}, exposure {rows[-1][2]} us, iso {rows[-1][3]}')
    finally:
        camera.stop()
        camera.join(5.0)
    logger.info('RESULT compensation | brightness | exposure (us) | ISO')
    for step, brightness, exposure, iso in rows:
        logger.info(f'RESULT {step:+12d} | {brightness:10.1f} | {exposure:13d} | {iso:4d}')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='stream one OAK4 through the oak4 backend and report')
    parser.add_argument('device_id', nargs='?', default='', help='device id or IP; the first found when left out')
    parser.add_argument('-s', '--seconds', type=float, default=10.0)
    parser.add_argument('--fps', type=float, default=60.0)
    parser.add_argument('--resolution', choices=[r.name for r in CameraResolution], default=CameraResolution.P720.name)
    parser.add_argument('--link', choices=[l.name for l in CameraLink], default=CameraLink.USB.name)
    parser.add_argument('--grey', action='store_true', help='grey frames off the color sensor')
    parser.add_argument('--depth', choices=[m.name for m in DepthModel], default=DepthModel.NEURAL_480.name)
    parser.add_argument('--no-depth', action='store_true', help='no depth on the device')
    parser.add_argument('--projector', type=float, default=0.0, help='dot projector brightness, 0 to 1')
    parser.add_argument('--flood-light', type=float, default=0.0, help='IR flood light brightness, 0 to 1')
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--view-tilt', type=float, default=None, help='turn the tilt correction on, the view at this tilt (°)')
    parser.add_argument('--placement', choices=[p.name for p in ReprojectionPlacement], default='', help='where the frame is straightened; left out, color on the PC, grey and the two models on the camera')
    parser.add_argument('--rotation', type=int, choices=[int(r) for r in Rotation], default=int(Rotation.DEG_0))
    parser.add_argument('--start', type=int, default=None, help='with --recording, the first frame fed; left out, the in marker\'s')
    parser.add_argument('--swing', type=float, default=0.0, help='with --recording, added to every second frame\'s tilt (°)')
    parser.add_argument('--recording', default='', help='feed the camera this recording folder at --fps, without depth')
    parser.add_argument('--warm-up', type=float, default=WARM_UP, help='with --recording, the seconds fed before the measured ones')
    parser.add_argument('--live-sensor', action='store_true',
                        help="with --recording, the color sensor and the IMU run beside the fed chain")
    parser.add_argument('--live-depth', action='store_true', help='with --recording, Neural Depth at --depth runs beside the fed chain')
    parser.add_argument('--app', choices=['low_flow', 'deep_flow'], default='low_flow', help="whose settings the chain, the PC's stages and the sensors beside a feed run by; the PC's models are low_flow's either way")
    parser.add_argument('--interval', type=int, default=None, help="frames from one run of the PC's pose model to the next; left out, the app's")
    parser.add_argument('--image', default='', help='with --recording, write the last frame with its boxes and keypoints here')
    times = parser.add_mutually_exclusive_group()
    times.add_argument('--pc', action='store_true', help="with --recording, time the PC's stages on the frames, no model on the camera")
    times.add_argument('--node-times', action='store_true', help="with --recording, report the time each of the camera's nodes takes")
    parser.add_argument('--model-chain', choices=[c.name for c in ModelChain], default=ModelChain.PERSONS.name,
                        help='the models on the device')
    parser.add_argument('--pose-model', choices=[m.name for m in PoseDetectorModel], default=PoseDetectorModel.RTMPOSE_L.name,
                        help="the PC's pose model")
    parser.add_argument('--compensation', action='store_true',
                        help='step auto exposure compensation from -3 to +3 and report each step\'s brightness, exposure and ISO')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    DROPS.attach()

    devices: list[str] = get_device_list(verbose=True)
    if not devices:
        logger.error('no device found: is the camera on USB, or on the switch with PoE+?')
        return 1
    settings = ProbeCameraSettings()
    settings.device_id = args.device_id or devices[0]
    settings.fps = args.fps
    settings.resolution = CameraResolution[args.resolution]
    settings.ethernet_resolution = CameraResolution[args.resolution]
    settings.link = CameraLink[args.link]
    settings.color = not args.grey
    settings.ir_lights.dot_projector = args.projector
    settings.ir_lights.flood_light = args.flood_light
    settings.mirror = args.mirror
    settings.rotation = Rotation(args.rotation)
    settings.tilt_correction = args.view_tilt is not None
    settings.view_tilt = args.view_tilt or 0.0
    settings.initialize()
    pose_model = PoseDetectorModel[args.pose_model]
    model_chain: ModelChain = ModelChain[args.model_chain]
    placement: ReprojectionPlacement = (ReprojectionPlacement[args.placement] if args.placement
                                        else ReprojectionPlacement.CAMERA if args.grey or model_chain.poses else ReprojectionPlacement.PC)
    if args.pc:
        placement, model_chain = ReprojectionPlacement.PC, ModelChain.OFF
    setup = app_setup(args.app, args.interval)
    if args.compensation:
        return probe_compensation(settings, setup)
    if args.recording:
        sensors: LiveSensors | None = None
        if args.live_sensor or args.live_depth:
            if args.live_depth and not hasattr(setup.camera.cam_0, 'depth'):
                logger.error(f'{args.app} has no depth: --live-depth takes --app deep_flow')
                return 1
            sensors = LiveSensors(settings, setup.camera.cam_0, args.live_sensor, DepthModel[args.depth] if args.live_depth else None)
        return probe_recording(settings, model_chain, placement, setup, pc_model_settings(args.app, setup, pose_model),
                               Path(args.recording), args.warm_up, args.seconds, args.image, args.start, args.swing, with_pc=args.pc, node_times=args.node_times, sensors=sensors)
    depth_model: DepthModel = DepthModel.OFF if args.no_depth else DepthModel[args.depth]
    depth: DepthSettings = DepthSettings()
    depth.initialize()

    frames: list[CameraFrame] = []
    depths: list[CameraFrame] = []
    tracklets: list[list[CameraTracklet]] = []
    camera = Camera(settings, depth_model=depth_model, depth=depth, ir_lights=settings.ir_lights, model_chain=model_chain, reprojection_placement=placement,
                    **chain_settings(setup))
    camera.add_frame_callback(lambda frame: (frames if frame.kind == FrameType.VIDEO else depths).append(frame))
    poses: list[CameraPoses] = []
    camera.add_tracklet_callback(lambda message: tracklets.append(message.tracklets))
    camera.add_poses_callback(poses.append)
    camera.start()
    started: float = time.perf_counter()
    video_latency: list[float] = []
    tracker_latency: list[float] = []
    depth_latency: list[float] = []
    video_fps: float = 0.0              # the last live ones: closing the camera clears the readings
    depth_fps: float = 0.0
    while time.perf_counter() - started < args.seconds and camera.is_alive():
        time.sleep(0.5)
        camera.update(time.perf_counter())
        video_fps, depth_fps = settings.readings.video_fps, settings.readings.depth_fps
        video_latency.append(settings.readings.video_latency)
        tracker_latency.append(settings.readings.tracker_latency)
        depth_latency.append(settings.readings.depth_latency)
        logger.info(f'{len(frames)} frames, {settings.readings.video_fps:.1f} fps, {settings.readings.video_latency:.1f} ms, '
                    f'{len(tracklets)} tracklet messages, {settings.readings.tracker_fps:.1f}/s, {settings.readings.tracker_latency:.1f} ms, '
                    f'{len(depths)} depth frames, {settings.readings.depth_fps:.1f} fps, {settings.readings.depth_latency:.1f} ms, '
                    f'exposure {settings.sensor.exposure} us iso {settings.sensor.iso}, '
                    f'tilt {settings.readings.tilt_measured:+.1f} roll {settings.readings.roll_measured:+.1f}, '
                    f'cpu {settings.readings.cpu:.0f} % memory {settings.readings.memory:.0f} % {settings.readings.temperature:.0f} C, '
                    f'link {settings.readings.link}')
    camera.stop()
    camera.join(5.0)

    if not frames:
        logger.error('no frame arrived')
        return 1
    first: CameraFrame = frames[0]
    settled_video, settled_tracker = video_latency[len(video_latency) // 2:], tracker_latency[len(tracker_latency) // 2:]
    logger.info(f'capture to arrival, second half of the run: frames mean {sum(settled_video) / len(settled_video):.1f} ms, '
                f'max {max(settled_video):.1f}; boxes mean {sum(settled_tracker) / len(settled_tracker):.1f} ms, max {max(settled_tracker):.1f}')
    if depths:
        settled_depth = depth_latency[len(depth_latency) // 2:]
        depth_gaps = [b.timestamp - a.timestamp for a, b in zip(depths, depths[1:])]
        valid: float = float((depths[-1].image > 0).mean()) * 100.0
        logger.info(f'{len(depths)} depth frames of {depths[-1].image.shape} {depths[-1].image.dtype}, {valid:.1f} % valid; '
                    f'{depth_fps:.1f} fps, worst gap {max(depth_gaps, default=0.0) * 1000:.1f} ms, '
                    f'latency mean {sum(settled_depth) / len(settled_depth):.1f} ms, max {max(settled_depth):.1f}')
        logger.info(f'RESULT depth: dropped {camera.depth_drops.total}, alignment {depths[-1].alignment}')
    gaps = [b.timestamp - a.timestamp for a, b in zip(frames, frames[1:])]
    settled = [frame for frame in frames if frame.timestamp >= first.timestamp + WARM_UP]
    if len(settled) > 1:
        span: float = settled[-1].timestamp - settled[0].timestamp
        skipped: int = sum(round((b.timestamp - a.timestamp) * settings.fps) - 1 for a, b in zip(settled, settled[1:]))
        logger.info(f'RESULT live, {len(settled)} frames after {WARM_UP:.0f} s: {(len(settled) - 1) / span:.2f}/s, {skipped} skipped, capture to '
                    f'arrival {spread([f.arrival - f.timestamp for f in settled if f.arrival is not None])}')
    logger.info(f'{len(frames)} frames of {first.image.shape} {first.image.dtype}; '
                f'{video_fps:.1f} fps average, worst gap {max(gaps) * 1000:.1f} ms' if gaps else 'one frame')
    people = [t for message in tracklets for t in message]
    found = [pose for message in poses for pose in message.poses]
    if people:
        sample = people[-1]
        logger.info(f'{len(people)} tracklets in {len(tracklets)} messages, {len(found)} poses in {len(poses)}; '
                    f'last: id {sample.id} {sample.status.name} box {sample.roi.x:.2f},{sample.roi.y:.2f} '
                    f'{sample.roi.width:.2f}x{sample.roi.height:.2f}'
                    + (f', keypoints {found[-1].keypoints.shape} scores {found[-1].keypoints[:, 2].min():.2f}..'
                       f'{found[-1].keypoints[:, 2].max():.2f}' if found else ''))
    elif model_chain != ModelChain.OFF:
        logger.info('no tracklet arrived: nobody in view, or the model did not run')
    if camera.slot_join is not None:
        logger.info(f'pose chain: {camera.slot_join.joined} frames joined, {camera.tracklet_drops.total} without slots')
    logger.info(f'lens: field {settings.readings.fov_factory:.1f} deg; '
                f'tilt {settings.readings.tilt_measured:+.1f} roll {settings.readings.roll_measured:+.1f} deg')
    return 0


if __name__ == '__main__':
    sys.exit(main())
