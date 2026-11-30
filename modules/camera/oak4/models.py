"""The models on the OAK4 and its tracker: which chain runs, their archives, and their output as the contract
carries it."""

import logging

import depthai as dai
import numpy as np

from modules.pose import decode_simcc, NUM_KEYPOINTS, SIMCC_SPLIT_RATIO

from .. import ModelChain

logger = logging.getLogger(__name__)

# The chains' archives in `data/models`, the zoo's fetched by `scripts/oak4_models.py`: DETECTOR YOLOv8n, ONE_MODEL
# YOLOv8-pose, TWO_MODELS DETECTOR's YOLOv8n and RTMPose-l, the PC's pose model, on each player's crop.

PERSON_DETECTOR_ARCHIVE: str = 'yolov8n_coco_640x512_rvc4.tar.xz'     # compiled through HubAI: the zoo has no 5:4 size
POSE_MODEL: str = 'luxonis/yolov8-nano-pose-estimation:coco-512x288'
POSE_ARCHIVE: str = 'yolov8n_pose_coco_512x288_rvc4.tar.xz'
RTMPOSE_ARCHIVE: str = 'rtmpose_l_384x288_rvc4.tar.xz'      # compiled through HubAI (`scripts/oak4_compile.py`)
SIMCC_OUTPUTS: tuple[str, str] = ('simcc_x', 'simcc_y')     # RTMPose's
POSE_CROP_PADDING: float = 0.25         # the crop is the player's box times 1 + this, as the PC's (low_flow's `pose_crop.padding`)

TRACKER_TYPE: dai.TrackerType = dai.TrackerType.SHORT_TERM_IMAGELESS    # this chip has no ZERO_TERM_IMAGELESS, the `oakd` backend's type


def model_archives(chain: ModelChain) -> tuple[str | None, str | None]:
    """The (pose, detector) archive names of a chain: `build_pipeline` reads one model off the one
    that is set, and the two-model chain off both."""
    if chain == ModelChain.DETECTOR:
        return None, PERSON_DETECTOR_ARCHIVE
    if chain == ModelChain.TWO_MODELS:
        return RTMPOSE_ARCHIVE, PERSON_DETECTOR_ARCHIVE
    if chain == ModelChain.ONE_MODEL:
        return POSE_ARCHIVE, None
    return None, None


def nn_frame_type(archive: dai.NNArchive) -> dai.ImgFrame.Type:
    """The frame type the archive's model takes, off its config; BGR888i when it does not say."""
    try:
        name: str = str(archive.getConfig().model.inputs[0].preprocessing.daiType)
        return getattr(dai.ImgFrame.Type, name.split('.')[-1])
    except Exception as exc:
        logger.debug(f'archive names no frame type ({exc}): BGR888i')
        return dai.ImgFrame.Type.BGR888i


def check_simcc(archive: dai.NNArchive) -> None:
    """Refuses a top-down pose model whose outputs are not RTMPose's, by the archive's config."""
    size: tuple[int, int] | None = archive.getInputSize()
    outputs: dict[str, list[int]] = {str(o.name): list(o.shape or ()) for o in archive.getConfig().model.outputs}
    if size is None or any(outputs.get(name) != [1, NUM_KEYPOINTS, round(side * SIMCC_SPLIT_RATIO)]
                           for name, side in zip(SIMCC_OUTPUTS, size)):
        raise ValueError(f"the pose model's outputs are not RTMPose's: input {size}, outputs {outputs}")


def tracklet_keypoints(detection: dai.ImgDetection) -> np.ndarray | None:
    """The detection's landmarks as the contract carries them: (17, 3) float32, x and y normalized
    to the frame the detector saw (the delivered frame, stretched into the model), and the score;
    None when the detection carries none."""
    points = detection.getKeypoints()
    if len(points) != NUM_KEYPOINTS:
        return None
    return np.array([(p.imageCoordinates.x, p.imageCoordinates.y, p.confidence) for p in points], dtype=np.float32)


def simcc_keypoints(message: dai.NNData) -> tuple[np.ndarray, np.ndarray]:
    """A crop's points from the top-down pose model, (17, 2) normalized to the crop, and their scores (17)."""
    simcc_x, simcc_y = [np.asarray(message.getTensor(name, True), np.float32).reshape(1, NUM_KEYPOINTS, -1)
                        for name in SIMCC_OUTPUTS]
    points, scores = decode_simcc(simcc_x, simcc_y)
    crop_size = np.array([simcc_x.shape[2], simcc_y.shape[2]], np.float32) / SIMCC_SPLIT_RATIO
    return points[0] / crop_size, scores[0]


def keypoints_in_frame(points: np.ndarray, scores: np.ndarray, crop: dai.ImgTransformation | None,
                       frame: dai.ImgTransformation | None) -> np.ndarray | None:
    """A crop's points, normalized to it, and their scores in the delivered frame, as the contract
    carries them: (17, 3) float32, x and y normalized to the frame, and the score. `crop` is the crop's
    transformation, `frame` the delivered frame's (both descend from the same sensor, so depthai remaps
    one into the other); None without one to remap through."""
    if crop is None or frame is None:
        return None
    width, height = frame.getSize()
    rows: list[tuple[float, float, float]] = []
    for (x, y), score in zip(points.tolist(), scores.tolist()):
        q = crop.remapPointTo(frame, dai.Point2f(x, y, True))
        if q.isNormalized():
            rows.append((q.x, q.y, score))
        else:
            rows.append((q.x / width, q.y / height, score))
    return np.array(rows, dtype=np.float32)
