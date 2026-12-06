"""The depthai pipeline of one OAK-D camera: its source (the sensor or clips), the warp, the video output, the
detector and tracker, the IMU and the system logger."""

from pathlib import Path
import logging

import depthai as dai

from ..geometry import CameraResolution, MountConfig, mode_size, frame_size
from ..oak_device import add_system_logger, CameraPersonDetectorSettings, IMU_RATE_HZ, TRACKER_PERSON_LABEL

from .models import ModelPipeline, YOLOV8_WIDE_6S, YOLOV8_WIDE_7S, YOLOV8_SQUARE_6S, YOLOV8_SQUARE_7S, detector_input_size, \
    TRACKER_TYPE
from .sensor import mono_mode, color_mode
from .warp_mesh import build_warp_mesh, clip_warp_mesh

logger = logging.getLogger(__name__)


# The XLink streams between the device and the host, named once for both ends.
VIDEO_STREAM: str = 'video'             # the delivered frames
TRACKLETS_STREAM: str = 'tracklets'     # the object tracker's output
IMU_STREAM: str = 'imu'                 # the accelerometer, on a device
CONTROL_STREAM: str = 'control'         # the sensor controls, on a device
CLIPS_STREAM: str = 'clips'             # the clip camera's frames, in
SYSTEM_STREAM: str = 'system'           # the device's CPU, memory and temperature

MODELS: Path = Path(__file__).resolve().parents[3] / 'data' / 'models'     # the repository's models folder


def model_path(square: bool, clips: bool) -> Path:
    """The detector blob for this frame shape; the clip camera's has one shave more."""
    if square:
        name: str = YOLOV8_SQUARE_7S if clips else YOLOV8_SQUARE_6S
    else:
        name = YOLOV8_WIDE_7S if clips else YOLOV8_WIDE_6S
    return MODELS / name


def build_pipeline(
    pipeline: dai.Pipeline,
    fps: float,
    color: bool,
    square: bool,
    model_pipeline: ModelPipeline,
    resolution: CameraResolution,
    mount: MountConfig,
    frame_height: int = 0,
    clips: bool = False,
    warp: bool = True,
    detector: CameraPersonDetectorSettings | None = None,
) -> None:
    """Build the camera's pipeline into `pipeline`; `detector` is the detector's thresholds, with a detector; `clips` takes the frames from the host; `warp` straightens them on
    the device (CAMERA, or a raw clip at CAMERA), else they go out as they come, for the PC to straighten (PC) or
    straight already; `frame_height` is the delivered height (the `frame_height` setting), 0 the mode's rows."""
    src_size: tuple[int, int] = mode_size(resolution)
    out_size: tuple[int, int] = frame_size(resolution, square, frame_height)
    logger.info("OAK pipeline: %s, %s, %s%s%s", 'square' if square else 'wide', 'color' if color else 'mono',
                'detector, ' if model_pipeline == ModelPipeline.PERSONS else '', 'clips' if clips else 'sensor', ', the warp' if warp else '')

    if clips:
        source: dai.Node.Output = add_clip_input(pipeline, src_size, out_size, color)
    else:
        source = add_sensor(pipeline, color, resolution, fps)
    frames: dai.Node.Output = add_warp(pipeline, source, src_size, out_size, color, mount, clips) if warp else source
    add_video_output(pipeline, frames)
    if model_pipeline == ModelPipeline.PERSONS:
        assert detector is not None
        add_detector(pipeline, frames, square, model_path(square, clips), detector)
    if not clips:
        add_imu(pipeline)
    add_system_output(pipeline)


def add_sensor(pipeline: dai.Pipeline, color: bool, resolution: CameraResolution, fps: float) -> dai.Node.Output:
    """The sensor at its mode, with its control stream: color off `preview` (planar BGR), mono off the left
    camera; returns its frame output."""
    camera: dai.node.ColorCamera | dai.node.MonoCamera
    if color:
        camera = pipeline.create(dai.node.ColorCamera)
        camera.setResolution(color_mode(resolution))
        camera.setFps(fps)
        camera.setInterleaved(False)
        camera.setPreviewSize(*mode_size(resolution))
        frames: dai.Node.Output = camera.preview
    else:
        camera = pipeline.create(dai.node.MonoCamera)
        camera.setCamera("left")
        camera.setResolution(mono_mode(resolution))
        camera.setFps(fps)
        frames = camera.out

    control: dai.node.XLinkIn = pipeline.create(dai.node.XLinkIn)
    control.setStreamName(CONTROL_STREAM)
    control.out.link(camera.inputControl)
    return frames


def add_clip_input(pipeline: dai.Pipeline, src_size: tuple[int, int], out_size: tuple[int, int],
                   color: bool) -> dai.Node.Output:
    """The clip camera's frames, in. The ceiling takes a clip at the sensor's size or the delivered one."""
    channels: int = 3 if color else 1
    clips: dai.node.XLinkIn = pipeline.create(dai.node.XLinkIn)
    clips.setStreamName(CLIPS_STREAM)
    clips.setMaxDataSize(max(src_size[0] * src_size[1], out_size[0] * out_size[1]) * channels)
    return clips.out


def add_warp(pipeline: dai.Pipeline, source: dai.Node.Output, src_size: tuple[int, int], out_size: tuple[int, int],
             color: bool, mount: MountConfig, clips: bool) -> dai.Node.Output:
    """The warp from the sensor's frame to the delivered one; for clips, only the part a
    recording does not carry yet (`clip_warp_mesh`). Returns its output."""
    warp: dai.node.Warp = pipeline.create(dai.node.Warp)
    if clips:
        mesh, mesh_w, mesh_h = clip_warp_mesh(src_size, out_size, src_size[0], mount)
    else:
        mesh, mesh_w, mesh_h = build_warp_mesh(src_size, out_size, src_size[0], mount)
    warp.setMaxOutputFrameSize(out_size[0] * out_size[1] * (3 if color else 1))
    warp.setOutputSize(*out_size)
    warp.setWarpMesh(mesh, mesh_w, mesh_h)
    source.link(warp.inputImage)
    return warp.out


def add_video_output(pipeline: dai.Pipeline, frames: dai.Node.Output) -> None:
    video: dai.node.XLinkOut = pipeline.create(dai.node.XLinkOut)
    video.setStreamName(VIDEO_STREAM)
    frames.link(video.input)


def add_detector(pipeline: dai.Pipeline, frames: dai.Node.Output, square: bool, blob: Path, detector: CameraPersonDetectorSettings) -> None:
    """The detector branch: the frame stretched into the blob (a square one kept), YOLO with the thresholds as they are
    now, the device's object tracker on the network's passthrough, so only on inferred frames, and the tracklet
    output."""
    manip: dai.node.ImageManip = pipeline.create(dai.node.ImageManip)
    manip.initialConfig.setFrameType(dai.ImgFrame.Type.BGR888p)
    manip.initialConfig.setResize(*detector_input_size(blob))
    manip.initialConfig.setKeepAspectRatio(square)
    frames.link(manip.inputImage)

    network: dai.node.YoloDetectionNetwork = pipeline.create(dai.node.YoloDetectionNetwork)
    network.setBlobPath(blob)
    network.setNumInferenceThreads(2)
    network.setNumClasses(80)
    network.setCoordinateSize(4)
    network.setConfidenceThreshold(detector.confidence)
    network.setIouThreshold(detector.overlap)
    network.input.setBlocking(False)
    manip.out.link(network.input)

    tracker: dai.node.ObjectTracker = pipeline.create(dai.node.ObjectTracker)
    tracker.setDetectionLabelsToTrack([TRACKER_PERSON_LABEL])
    tracker.setTrackerType(TRACKER_TYPE)
    tracker.setTrackerIdAssignmentPolicy(dai.TrackerIdAssignmentPolicy.SMALLEST_ID)
    network.passthrough.link(tracker.inputTrackerFrame)
    network.passthrough.link(tracker.inputDetectionFrame)
    network.out.link(tracker.inputDetections)

    tracklets: dai.node.XLinkOut = pipeline.create(dai.node.XLinkOut)
    tracklets.setStreamName(TRACKLETS_STREAM)
    tracker.out.link(tracklets.input)


def add_imu(pipeline: dai.Pipeline) -> None:
    """The raw accelerometer at `IMU_RATE_HZ`, for the IMU's readings (CAMERA.md, The OAK-D, The IMU's turn); a board without an IMU never sends."""
    imu: dai.node.IMU = pipeline.create(dai.node.IMU)
    imu.enableIMUSensor(dai.IMUSensor.ACCELEROMETER_RAW, IMU_RATE_HZ)
    imu.setBatchReportThreshold(1)
    imu.setMaxBatchReports(10)

    imu_out: dai.node.XLinkOut = pipeline.create(dai.node.XLinkOut)
    imu_out.setStreamName(IMU_STREAM)
    imu.out.link(imu_out.input)


def add_system_output(pipeline: dai.Pipeline) -> None:
    """The device's report of its load, on a device and with clips alike."""
    system: dai.node.XLinkOut = pipeline.create(dai.node.XLinkOut)
    system.setStreamName(SYSTEM_STREAM)
    add_system_logger(pipeline).link(system.input)
