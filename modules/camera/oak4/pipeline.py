"""The depthai 3 pipeline of one OAK4 camera on its own device: the color frame (cropped, undistorted, NV12), the grey
one through the warp or a recording's, the model chain and its tracker, Neural Depth aligned to the frame, and the
IMU (OAK4.md, the frame)."""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import logging
import os

import depthai as dai

from .. import ModelChain, Projection, ReprojectionPlacement, require_placement
from .depth_match import CAPTURE_TOLERANCE
from ..oak_device import add_system_logger, IMU_RATE_HZ, DETECTOR_CONFIDENCE_THRESHOLD, DETECTOR_OVERLAP_THRESHOLD, \
    TRACKER_PERSON_LABEL
from ..geometry import CameraResolution, MountConfig, frame_size, mode_size, WARP_MESH, warp_mesh, warp_reprojection_of

from .clip_input import FRAME_STREAM, WARP_STREAM
from .color_warp import ColorWarpNodes
from .models import model_archives, nn_frame_type, POSE_CROP_PADDING, TRACKER_TYPE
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
WARP_OUTPUT: str = 'warps'              # the Script's other output, each clip frame's warp
WARPED_CLIPS_SCRIPT: str = f"""
while True:
    clip = node.inputs['{CLIPS_INPUT}'].get()
    node.outputs['{WARP_OUTPUT}'].send(clip['{WARP_STREAM}'])
    node.outputs['{CLIPS_OUTPUT}'].send(clip['{FRAME_STREAM}'])
"""


@dataclass
class PipelineOutputs:
    """The pipeline's outputs and inputs the host reads and writes; without a sensor no control and no IMU."""
    video: dai.Node.Output
    system: dai.Node.Output
    control: dai.Node.Input | None = None
    imu: dai.Node.Output | None = None
    tracklets: dai.Node.Output | None = None
    poses: dai.Node.Output | None = None
    depth: dai.Node.Output | None = None
    depth_config: dai.Node.Input | None = None


def delivered_size(color: bool, resolution: CameraResolution, frame_height: int = 0) -> tuple[int, int]:
    """The delivered frame: color 5:4, as the Camera node crops it, grey the sensor mode's full width."""
    return direct_size(resolution) if color else frame_size(resolution, False, frame_height)


def add_camera(
    pipeline: dai.Pipeline,
    fps: float,
    color: bool,
    resolution: CameraResolution,
    mount: MountConfig,
    frame_height: int = 0,
) -> tuple[dai.Node.Output, dai.Node.Input]:
    """The sensor as the pipeline's frames source: the color frame (cropped, undistorted, NV12) or the grey one through
    the warp, and the sensor's control input; `frame_height` is the delivered height, 0 the sensor's rows."""
    src_size: tuple[int, int] = mode_size(resolution)
    out_size: tuple[int, int] = delivered_size(color, resolution, frame_height)
    logger.info("OAK4 frames: %dx%d, %s", out_size[0], out_size[1], 'color' if color else 'grey')
    camera: dai.node.Camera = pipeline.create(dai.node.Camera).build(SENSOR_SOCKET)
    if color:
        frames: dai.Node.Output = camera.requestOutput(out_size, dai.ImgFrame.Type.NV12, dai.ImgResizeMode.CROP, fps=fps,
                                                       enableUndistortion=True)
    else:
        frames = add_warp(pipeline, camera.requestOutput(src_size, dai.ImgFrame.Type.GRAY8, fps=fps), src_size, out_size, mount)
    return frames, camera.inputControl


def add_clips(pipeline: dai.Pipeline) -> tuple[dai.Node.Output, dai.Node.Input]:
    """A recording as the pipeline's frames source: a Script that forwards each message as it came, and its input,
    which the host's clip queue feeds."""
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(CLIPS_SCRIPT)
    logger.info("OAK4 frames: a recording's clips")
    return script.outputs[CLIPS_OUTPUT], script.inputs[CLIPS_INPUT]


def add_warped_clips(pipeline: dai.Pipeline, warp: ColorWarpNodes) -> tuple[dai.Node.Output, dai.Node.Input]:
    """A recording as the pipeline's frames source through the `warp`: each message holds a frame and its own warp's
    config, so a frame dropped on the way takes its config along, and the Script hands the nodes the two."""
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(WARPED_CLIPS_SCRIPT)
    warp.configs.setWaitForMessage(True)                # one config a frame
    for each in (warp.frames, warp.bgr, warp.configs):  # none dropped without the other
        each.setBlocking(True)
    script.outputs[WARP_OUTPUT].link(warp.configs)
    script.outputs[CLIPS_OUTPUT].link(warp.frames)
    logger.info("OAK4 frames: a recording's clips, straightened on the camera")
    return warp.out, script.inputs[CLIPS_INPUT]


def check_placement(color: bool, placement: ReprojectionPlacement, projection: Projection, depth: bool) -> None:
    """Refuses a placement of the reprojection the OAK4 cannot run. The grey frame goes through the device's Warp, which
    warps grey only (Luxonis's Warp node page); the color frame is straightened on either side, on the device by a
    homography, so no panorama, and not with depth, which is aligned to the frame as the sensor took it."""
    if not color:
        require_placement(placement, {ReprojectionPlacement.DEVICE}, "the OAK4's grey frame")
        return
    require_placement(placement, set(ReprojectionPlacement), "the OAK4's color frame")
    if placement == ReprojectionPlacement.DEVICE:
        if projection == Projection.CYLINDRICAL:
            raise ValueError("the OAK4's color frame: reprojection_placement DEVICE with projection CYLINDRICAL is not "
                             "built; its device warp is a homography, which a panorama is not")
        if depth:
            raise ValueError("the OAK4's color frame: reprojection_placement DEVICE with depth is not built; the depth "
                             "is aligned to the frame as the sensor took it")


def build_pipeline(
    pipeline: dai.Pipeline,
    frames: dai.Node.Output,
    control: dai.Node.Input | None,
    fps: float,
    model_chain: ModelChain,
    models: Path,
    depth_model: DepthModel | None = None,
) -> PipelineOutputs:
    """Build the camera's pipeline into `pipeline`, the one bound to its device, on the frames of its source
    (`add_camera`), whose sensor `control` sets, or of a recording (`add_clips`), `control` None: no sensor and so no
    IMU; the `model_chain` with its archives from `models` (`model_archives`), and the depth of `depth_model`, none for
    None."""
    pose, detector = model_archives(model_chain)
    logger.info("OAK4 pipeline: %s%s", f'model chain {model_chain.name}',
                f', depth {depth_model.name}' if depth_model is not None else '')
    imu: dai.Node.Output | None = add_imu(pipeline) if control is not None else None
    tracklets: dai.Node.Output | None = None
    poses: dai.Node.Output | None = None
    if model_chain == ModelChain.TWO_MODELS:
        assert pose is not None and detector is not None
        tracklets, poses = add_pose_chain(pipeline, frames, fps, models / detector, models / pose)
    elif model_chain in (ModelChain.ONE_MODEL, ModelChain.DETECTOR):
        model: str | None = pose or detector
        assert model is not None
        tracklets = add_one_model_chain(pipeline, frames, models / model)
    depth: dai.Node.Output | None = None
    depth_config: dai.Node.Input | None = None
    if depth_model is not None:
        depth, depth_config = add_depth(pipeline, fps, depth_model)
    return PipelineOutputs(video=frames, system=add_system_logger(pipeline), control=control, imu=imu,
                           tracklets=tracklets, poses=poses, depth=depth, depth_config=depth_config)


def add_warp(pipeline: dai.Pipeline, source: dai.Node.Output, src_size: tuple[int, int],
             out_size: tuple[int, int], mount: MountConfig) -> dai.Node.Output:
    """The warp from the sensor's frame to the delivered one, undoing the mount's tilt and roll, the mesh from the
    shared geometry."""
    mesh: list[tuple[float, float]] = warp_mesh(warp_reprojection_of(src_size, out_size, src_size[0], mount),
                                                mount.mirror)
    warp: dai.node.Warp = pipeline.create(dai.node.Warp)
    warp.setMaxOutputFrameSize(out_size[0] * out_size[1])
    warp.setOutputSize(*out_size)
    warp.setWarpMesh(mesh, WARP_MESH, WARP_MESH)
    source.link(warp.inputImage)
    return warp.out


def add_one_model_chain(pipeline: dai.Pipeline, frames: dai.Node.Output, archive_path: Path) -> dai.Node.Output:
    """The model on the delivered frame, decoded by its archive's config, and the device's tracker on its detections;
    returns the tracklets, with a pose model's keypoints in their source detections."""
    network = add_detector(pipeline, frames, dai.NNArchive(archive_path))
    return add_tracker(pipeline, network.passthrough, network.out)


def add_detector(pipeline: dai.Pipeline, frames: dai.Node.Output, archive: dai.NNArchive) -> dai.node.DetectionNetwork:
    """The delivered frame stretched into the model and the network on it: the first stage of every chain."""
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
    network.setConfidenceThreshold(DETECTOR_CONFIDENCE_THRESHOLD)
    network.detectionParser.setIouThreshold(DETECTOR_OVERLAP_THRESHOLD)
    network.input.setBlocking(False)
    manip.out.link(network.input)
    return network


def add_tracker(pipeline: dai.Pipeline, frames: dai.Node.Output, detections: dai.Node.Output) -> dai.Node.Output:
    """The device's object tracker on the players; `frames` are the frames the detections were made
    on (the network's passthrough), so it only ever sees frames that were inferred."""
    tracker: dai.node.ObjectTracker = pipeline.create(dai.node.ObjectTracker)
    tracker.setDetectionLabelsToTrack([TRACKER_PERSON_LABEL])
    tracker.setTrackerType(TRACKER_TYPE)
    tracker.setTrackerIdAssignmentPolicy(dai.TrackerIdAssignmentPolicy.SMALLEST_ID)
    frames.link(tracker.inputTrackerFrame)
    frames.link(tracker.inputDetectionFrame)
    detections.link(tracker.inputDetections)
    return tracker.out


def add_pose_chain(pipeline: dai.Pipeline, frames: dai.Node.Output, fps: float, detector_archive: Path,
                   pose_archive: Path) -> tuple[dai.Node.Output, dai.Node.Output]:
    """The two-model chain (depthai-nodes): the detector, a crop per player cut on the device, the top-down pose
    model on each, and the crops' keypoints gathered per frame beside their detections; returns the tracklets and
    the gathered keypoints, which `KeypointJoin` puts together. The parser's score threshold is off, as it would
    drop keypoints and leave the rest unnumbered."""
    level: str | None = os.environ.pop('DEPTHAI_LEVEL', None)   # depthai_nodes rejects depthai's `error` at import
    try:
        from depthai_nodes.node import ImgDetectionsFilter, FrameCropper, ParsingNeuralNetwork, GatherData
    finally:
        if level is not None:
            os.environ['DEPTHAI_LEVEL'] = level

    detector = add_detector(pipeline, frames, dai.NNArchive(detector_archive))
    persons: ImgDetectionsFilter = pipeline.create(ImgDetectionsFilter).build(detector.out)
    persons.keepLabels([TRACKER_PERSON_LABEL])

    pose = dai.NNArchive(pose_archive)
    crop_size: tuple[int, int] | None = pose.getInputSize()
    if crop_size is None:
        raise ValueError(f'{pose_archive.name} names no input size')
    cropper: FrameCropper = pipeline.create(FrameCropper).fromImgDetections(
        persons.out, outputSize=crop_size, resizeMode=dai.ImageManipConfig.ResizeMode.LETTERBOX,
        padding=POSE_CROP_PADDING).build(frames)
    network: ParsingNeuralNetwork = pipeline.create(ParsingNeuralNetwork).build(cropper.out, pose)
    network.getParser(0).setScoreThreshold(0.0)  # pyright: ignore[reportAttributeAccessIssue]
    gather: GatherData = pipeline.create(GatherData).build(int(round(fps)), network.out, persons.out)

    tracklets: dai.Node.Output = add_tracker(pipeline, detector.passthrough, persons.out)
    return tracklets, gather.out


def add_depth(pipeline: dai.Pipeline, fps: float, model: DepthModel) -> tuple[dai.Node.Output, dai.Node.Input]:
    """Neural Depth off the stereo pair, on the left camera's view, aligned on the GPU and not by `ImageAlign` (OAK4.md,
    depth); returns one message group a frame, its depth (`DEPTH_STREAM`) with its confidence (`CONFIDENCE_STREAM`),
    and the config input."""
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
