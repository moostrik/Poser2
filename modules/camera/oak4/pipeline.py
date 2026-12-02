"""The depthai 3 pipeline of one OAK4 camera on its own device: the color frame (cropped, undistorted, NV12), the grey
one through the warp or a recording's, the model chain and its tracker, Neural Depth aligned to the frame, and the
IMU (OAK4.md, the frame)."""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import logging

import depthai as dai

from modules.pose import PoseModel
from modules.tracker import LOST_TIME

from .. import ModelChain, Projection, ReprojectionPlacement, require_placement
from .depth_match import CAPTURE_TOLERANCE
from ..oak_device import add_system_logger, DetectorSettings, IMU_RATE_HZ, TRACKER_PERSON_LABEL
from ..geometry import CameraResolution, MountConfig, frame_size, mode_size, WARP_MESH, warp_mesh, warp_reprojection_of

from .clip_input import FRAME_STREAM, WARP_STREAM
from .color_warp import ColorWarpNodes
from .models import DetectorModel, model_archives, nn_frame_type, check_keypoints, TRACKER_TYPE
from .nms import add_nms, NmsNodes
from .player_masks import add_player_masks
from .pose_crop import add_pose_crop, PoseCropNodes
from .pose_gather import add_pose_gather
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


@dataclass
class ModelChainOutputs:
    """A model chain's outputs and inputs the host reads and writes: its tracklets and its detector's thresholds; of the
    two-model chain also each frame's crops, its gathered poses and the crop Script's settings; with YOLO26N_SEG its
    player masks and the suppression's overlap."""
    tracklets: dai.Node.Output
    detector_config: dai.Node.Input
    crops: dai.Node.Output | None = None
    poses: dai.Node.Output | None = None
    crop_settings: dai.Node.Input | None = None
    masks: dai.Node.Output | None = None
    nms_settings: dai.Node.Input | None = None


@dataclass
class PipelineOutputs:
    """The pipeline's outputs and inputs the host reads and writes; without a sensor no control and no IMU."""
    video: dai.Node.Output
    system: dai.Node.Output
    control: dai.Node.Input | None = None
    imu: dai.Node.Output | None = None
    chain: ModelChainOutputs | None = None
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


def check_placement(color: bool, placement: ReprojectionPlacement, projection: Projection) -> None:
    """Refuses a placement of the reprojection the OAK4 cannot run. The grey frame goes through the device's Warp, which
    warps grey only (Luxonis's Warp node page); the color frame's models take it as it is or straightened on the device,
    by a homography, so no panorama."""
    if not color:
        require_placement(placement, {ReprojectionPlacement.CAMERA}, "the OAK4's grey frame")
        return
    require_placement(placement, set(ReprojectionPlacement), "the OAK4's color frame")
    if placement == ReprojectionPlacement.CAMERA and projection == Projection.CYLINDRICAL:
        raise ValueError("the OAK4's color frame: reprojection_placement CAMERA with projection CYLINDRICAL is not "
                         "built; its device warp is a homography, which a panorama is not")


def build_pipeline(
    pipeline: dai.Pipeline,
    frames: dai.Node.Output,
    model_frames: dai.Node.Output,
    control: dai.Node.Input | None,
    fps: float,
    model_chain: ModelChain,
    models: Path,
    pose_model: PoseModel = PoseModel.RTMPOSE_L,
    detector_model: DetectorModel = DetectorModel.YOLOV8N,
    depth_model: DepthModel | None = None,
    cam_id: int = 0,
    max_players: int = 1,
    detector: DetectorSettings | None = None,
) -> PipelineOutputs:
    """Build the camera's pipeline into `pipeline`, the one bound to its device, on the frames of its source
    (`add_camera`), whose sensor `control` sets, or of a recording (`add_clips`), `control` None: no sensor and so no
    IMU; on `model_frames`, the same frames or straightened (`add_color_warp`), the `model_chain` with its archives from
    `models` (`model_archives`), the two-model chain's pose model `pose_model` on up to `max_players` players, a chain's
    detector `detector_model` with the thresholds of `detector`; and the depth of `depth_model`, none for None."""
    pose_archive, detector_archive = model_archives(model_chain, pose_model, detector_model)
    logger.info("OAK4 pipeline: %s%s%s", f'model chain {model_chain.name}', f', {pose_archive}' if pose_archive is not None else '',
                f', depth {depth_model.name}' if depth_model is not None else '')
    imu: dai.Node.Output | None = add_imu(pipeline) if control is not None else None
    chain: ModelChainOutputs | None = None
    if model_chain == ModelChain.TWO_MODELS:
        assert pose_archive is not None and detector_archive is not None and detector is not None
        chain = add_pose_chain(pipeline, model_frames, models / detector_archive, models / pose_archive, detector, cam_id, max_players,
                               fps, masks=detector_model == DetectorModel.YOLO26N_SEG)
    elif model_chain == ModelChain.DETECTOR:
        assert detector_archive is not None and detector is not None
        chain = add_detector_chain(pipeline, model_frames, models / detector_archive, detector, fps)
    depth: dai.Node.Output | None = None
    depth_config: dai.Node.Input | None = None
    if depth_model is not None:
        depth, depth_config = add_depth(pipeline, fps, depth_model)
    return PipelineOutputs(video=frames, system=add_system_logger(pipeline), control=control, imu=imu,
                           chain=chain, depth=depth, depth_config=depth_config)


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


def add_detector_chain(pipeline: dai.Pipeline, frames: dai.Node.Output, archive_path: Path,
                       detector: DetectorSettings, fps: float) -> ModelChainOutputs:
    """The detector on the models' frame, decoded by its archive's config, and the device's tracker on its
    detections."""
    network = add_detector(pipeline, frames, dai.NNArchive(archive_path), detector)
    return ModelChainOutputs(add_tracker(pipeline, network.passthrough, network.out, fps), network.detectionParser.inputConfig)


def add_detector(pipeline: dai.Pipeline, frames: dai.Node.Output, archive: dai.NNArchive,
                 detector: DetectorSettings) -> dai.node.DetectionNetwork:
    """The models' frame stretched into the model and the network on it: the first stage of every chain."""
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


def add_tracker(pipeline: dai.Pipeline, frames: dai.Node.Output, detections: dai.Node.Output, fps: float) -> dai.Node.Output:
    """The device's object tracker on the players; `frames` are the frames the detections were made
    on (the network's passthrough), so it only ever sees frames that were inferred, at the camera's `fps`. A lost track
    ends after `LOST_TIME`, counted in its messages."""
    tracker: dai.node.ObjectTracker = pipeline.create(dai.node.ObjectTracker)
    tracker.setTrackletMaxLifespan(round(LOST_TIME * fps))
    tracker.setDetectionLabelsToTrack([TRACKER_PERSON_LABEL])
    tracker.setTrackerType(TRACKER_TYPE)
    tracker.setTrackerIdAssignmentPolicy(dai.TrackerIdAssignmentPolicy.SMALLEST_ID)
    frames.link(tracker.inputTrackerFrame)
    frames.link(tracker.inputDetectionFrame)
    detections.link(tracker.inputDetections)
    return tracker.out


def add_pose_chain(pipeline: dai.Pipeline, frames: dai.Node.Output, detector_archive: Path,
                   pose_archive: Path, detector: DetectorSettings, cam_id: int, max_players: int, fps: float,
                   masks: bool = False) -> ModelChainOutputs:
    """The two-model chain, all on the device: the detector and its tracker, and beside them a crop of each picked player
    as the PC's crop step cuts it, by the tracker's last box or the last pose (`add_pose_crop`, which the gathered poses
    go back to), and the top-down pose model on each; the tracklets, all of them, each frame's crop list as soon as it
    is made, whose slots `SlotJoin` puts on the tracklets, and its gathered poses (`add_pose_gather`). With `masks`
    the detector is a segmentation model whose parser runs no NMS: the suppression runs before the tracker (`add_nms`),
    and each frame's mask goes to the host labeled with the players' slots (`add_player_masks`)."""
    detection = add_detector(pipeline, frames, dai.NNArchive(detector_archive), detector)
    nms: NmsNodes | None = add_nms(pipeline, detection.out, detector.overlap) if masks else None
    tracklets: dai.Node.Output = add_tracker(pipeline, detection.passthrough, nms.kept if nms is not None else detection.out, fps)
    crop: PoseCropNodes = add_pose_crop(pipeline, frames, tracklets, pose_archive, cam_id, max_players)
    archive = dai.NNArchive(pose_archive)
    check_keypoints(archive)
    network: dai.node.NeuralNetwork = pipeline.create(dai.node.NeuralNetwork).build(crop.pictures, archive)
    network.setBackendProperties({'performance_profile': NN_PROFILE})
    network.input.setBlocking(True)             # each crop has its pose
    poses: dai.Node.Output = add_pose_gather(pipeline, crop.crops, network.out)
    poses.link(crop.last_poses)
    if nms is None:
        return ModelChainOutputs(tracklets, detection.detectionParser.inputConfig, crops=crop.crops, poses=poses,
                                 crop_settings=crop.settings)
    return ModelChainOutputs(tracklets, detection.detectionParser.inputConfig, crops=crop.crops, poses=poses,
                             crop_settings=crop.settings, masks=add_player_masks(pipeline, nms.grouped, tracklets, crop.crops),
                             nms_settings=nms.settings)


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
