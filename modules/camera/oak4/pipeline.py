"""The camera's parts of the depthai 3 pipeline of one OAK4 camera on its own device: the color frame (cropped,
undistorted, NV12) or a recording's, and the IMU (OAK4.md, the frame). The stages an app's pipeline adds are in
`stages/`."""

import logging

import depthai as dai


from .. import Projection
from ..oak_device import IMU_RATE_HZ
from ..geometry import CameraResolution

from .clip_input import FRAME_STREAM, WARP_STREAM
from .color_warp import ColorWarpNodes
from .sensor import SENSOR_SOCKET, direct_size

logger = logging.getLogger(__name__)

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
