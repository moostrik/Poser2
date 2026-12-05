"""The parts of the depthai 3 pipeline of one OAK4 camera on its own device: the color frame (cropped, undistorted, NV12)
or a recording's, the IMU, and the stages an app's pipeline adds: the detector, the pose model, and Neural Depth on the
left camera's view (aligned to the frame on the PC) (OAK4.md, the frame)."""

from datetime import timedelta
from pathlib import Path
import logging

import depthai as dai


from .. import Projection
from .depth_match import CAPTURE_TOLERANCE
from ..oak_device import CameraPersonDetectorSettings, IMU_RATE_HZ
from ..geometry import CameraResolution

from .clip_input import FRAME_STREAM, WARP_STREAM
from .color_warp import ColorWarpNodes
from .models import nn_frame_type, check_keypoints
from .sensor import SENSOR_SOCKET, STEREO_SOCKETS, STEREO_SIZE, DEPTH_MODELS, DepthModel, direct_size

logger = logging.getLogger(__name__)

DEPTH_STREAM: str = 'depth'             # the depth's name in the depth's message group
CONFIDENCE_STREAM: str = 'confidence'   # its confidence's

CLIPS_INPUT: str = 'clips'              # the Script's input, the clip frames
CLIPS_OUTPUT: str = 'frames'            # and its output, the same frames: depthai wants two names
CLIPS_SCRIPT: str = f"""
while True:
    node.outputs['{CLIPS_OUTPUT}'].send(node.inputs['{CLIPS_INPUT}'].get())
"""
WARP_OUTPUT: str = 'warps'              # the Script's other outputs: each clip frame's warp
WARP_FRAMES_OUTPUT: str = 'warp_frames'    # and the frame again, for the warp
WARPED_CLIPS_SCRIPT: str = f"""
while True:
    clip = node.inputs['{CLIPS_INPUT}'].get()
    node.outputs['{CLIPS_OUTPUT}'].send(clip['{FRAME_STREAM}'])
    node.outputs['{WARP_OUTPUT}'].send(clip['{WARP_STREAM}'])
    node.outputs['{WARP_FRAMES_OUTPUT}'].send(clip['{FRAME_STREAM}'])
"""


NN_PROFILE: str = 'sustained_high_performance'     # the pose network's clocks: the chip's profile for continuous load


def add_camera(
    pipeline: dai.Pipeline,
    fps: float,
    resolution: CameraResolution,
) -> tuple[dai.Node.Output, dai.Node.Input]:
    """The sensor as the pipeline's frames source: the color frame (cropped, undistorted, NV12), and the sensor's
    control input."""
    out_size: tuple[int, int] = direct_size(resolution)
    logger.info("OAK4 frames: %dx%d, color", out_size[0], out_size[1])
    camera: dai.node.Camera = pipeline.create(dai.node.Camera).build(SENSOR_SOCKET)
    frames: dai.Node.Output = camera.requestOutput(out_size, dai.ImgFrame.Type.NV12, dai.ImgResizeMode.CROP, fps=fps,
                                                   enableUndistortion=True)
    return frames, camera.inputControl


def add_clips(pipeline: dai.Pipeline) -> tuple[dai.Node.Output, dai.Node.Input]:
    """A recording as the pipeline's frames source: a Script that forwards each message as it came, and its input,
    which the host's clip queue feeds."""
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(CLIPS_SCRIPT)
    logger.info("OAK4 frames: a recording's clips")
    return script.outputs[CLIPS_OUTPUT], script.inputs[CLIPS_INPUT]


def add_warped_clips(pipeline: dai.Pipeline, warp: ColorWarpNodes) -> tuple[dai.Node.Output, dai.Node.Input]:
    """A recording as the pipeline's frames source, and through the `warp` its models': each message holds a frame and
    its own warp's config, so a frame dropped on the way takes its config along; the Script sends the frame on first, as
    it came, and then hands the warp the two."""
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(WARPED_CLIPS_SCRIPT)
    warp.configs.setWaitForMessage(True)                # one config a frame
    for each in (warp.frames, warp.bgr, warp.configs):  # none dropped without the other
        each.setBlocking(True)
    script.outputs[WARP_OUTPUT].link(warp.configs)
    script.outputs[WARP_FRAMES_OUTPUT].link(warp.frames)
    logger.info("OAK4 frames: a recording's clips, straightened on the camera for its models")
    return script.outputs[CLIPS_OUTPUT], script.inputs[CLIPS_INPUT]


def check_projection(projection: Projection) -> None:
    """Refuses a projection the models' copy cannot be straightened to: the device warp is a homography, so no
    panorama."""
    if projection == Projection.CYLINDRICAL:
        raise ValueError("the OAK4's color frame: models with projection CYLINDRICAL are not built; their copy is "
                         "straightened by the device warp, a homography, which a panorama is not")


def add_detector(pipeline: dai.Pipeline, frames: dai.Node.Output, archive: dai.NNArchive,
                 detector: CameraPersonDetectorSettings) -> dai.node.DetectionNetwork:
    """The models' frame stretched into the model and the network on it, decoded by its archive's config, at the
    thresholds of `detector` until `DetectorControl` sends them: the first stage of every pipeline with models. A
    YOLO26 parser runs no NMS: the suppression (`add_nms`) runs on its detections."""
    size: tuple[int, int] | None = archive.getInputSize()
    if size is None:
        raise ValueError('the model archive names no input size')
    manip: dai.node.ImageManip = pipeline.create(dai.node.ImageManip)
    manip.initialConfig.setOutputSize(size[0], size[1], dai.ImageManipConfig.ResizeMode.STRETCH)
    manip.initialConfig.setFrameType(nn_frame_type(archive))
    manip.setMaxOutputFrameSize(size[0] * size[1] * 3)
    frames.link(manip.inputImage)

    network: dai.node.DetectionNetwork = pipeline.create(dai.node.DetectionNetwork)
    network.setNNArchive(archive)
    network.setConfidenceThreshold(detector.confidence)
    network.detectionParser.setIouThreshold(detector.overlap)
    network.input.setBlocking(False)
    manip.out.link(network.input)
    return network


def add_pose_model(pipeline: dai.Pipeline, crops: dai.Node.Output, archive_path: Path) -> dai.Node.Output:
    """The top-down pose model at `archive_path` on each crop's picture (`add_pose_crop`), each crop's pose in order,
    on the chip's profile for continuous load; refused when its output is not the decoded points."""
    archive = dai.NNArchive(archive_path)
    check_keypoints(archive)
    network: dai.node.NeuralNetwork = pipeline.create(dai.node.NeuralNetwork).build(crops, archive)
    network.setBackendProperties({'performance_profile': NN_PROFILE})
    network.input.setBlocking(True)             # each crop has its pose
    return network.out


def add_depth(pipeline: dai.Pipeline, fps: float, model: DepthModel) -> tuple[dai.Node.Output, dai.Node.Input]:
    """Neural Depth off the stereo pair, on the left camera's view, aligned on the GPU and not by `ImageAlign` (OAK4.md,
    depth); returns one message group a frame, its depth (`DEPTH_STREAM`) with its confidence (`CONFIDENCE_STREAM`),
    and the config input, for the camera's depth part (`DepthFrames.link`)."""
    logger.info("OAK4 depth: %s", model.name)
    left, right = [pipeline.create(dai.node.Camera).build(socket, sensorFps=fps).requestOutput(STEREO_SIZE, fps=fps)
                   for socket in STEREO_SOCKETS]
    neural: dai.node.NeuralDepth = pipeline.create(dai.node.NeuralDepth).build(left, right, DEPTH_MODELS[model])
    sync: dai.node.Sync = pipeline.create(dai.node.Sync)
    sync.setSyncThreshold(timedelta(seconds=CAPTURE_TOLERANCE))
    neural.depth.link(sync.inputs[DEPTH_STREAM])
    neural.confidence.link(sync.inputs[CONFIDENCE_STREAM])
    return sync.out, neural.inputConfig


def add_imu(pipeline: dai.Pipeline) -> dai.Node.Output:
    """The raw accelerometer at `IMU_RATE_HZ`, which the camera averages into how it is mounted."""
    imu: dai.node.IMU = pipeline.create(dai.node.IMU)
    accelerometer = dai.IMUSensorConfig()
    accelerometer.sensorId = dai.IMUSensor.ACCELEROMETER_RAW
    accelerometer.reportRate = IMU_RATE_HZ
    imu.enableIMUSensor(accelerometer)
    imu.setBatchReportThreshold(1)
    imu.setMaxBatchReports(10)
    return imu.out
