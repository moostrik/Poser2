"""The models on the OAK4 and its tracker: which chain runs, and their archives."""

import logging

import depthai as dai

from modules.pose import PoseModel, NUM_KEYPOINTS

from .. import ModelChain

logger = logging.getLogger(__name__)

# The chains' archives in `data/models`: DETECTOR YOLOv8n, TWO_MODELS DETECTOR's YOLOv8n and RTMPose (`PoseModel`) on
# each player's crop.

PERSON_DETECTOR_ARCHIVE: str = 'yolov8n_coco_640x512_rvc4.tar.xz'     # compiled through HubAI: the zoo has no 5:4 size
RTMPOSE_ARCHIVES: dict[PoseModel, str] = {      # compiled by `scripts/oak4_compile.py`
    PoseModel.RTMPOSE_L: 'rtmpose_l_384x288_rvc4.tar.xz',
    PoseModel.RTMPOSE_M: 'rtmpose_m_256x192_rvc4.tar.xz',
}
KEYPOINTS_OUTPUT: str = 'keypoints'     # RTMPose's in its archives, (1, 17, 3): x and y normalized to the crop, and the score
POSE_CROP_PADDING: float = 0.25         # the crop is the player's box times 1 + this, as the PC's (low_flow's `pose_crop.padding`)

TRACKER_TYPE: dai.TrackerType = dai.TrackerType.SHORT_TERM_IMAGELESS    # this chip has no ZERO_TERM_IMAGELESS, the `oakd` backend's type


def model_archives(chain: ModelChain, pose_model: PoseModel) -> tuple[str | None, str | None]:
    """The (pose, detector) archive names of a chain, the two-model chain's pose model `pose_model`."""
    if chain == ModelChain.DETECTOR:
        return None, PERSON_DETECTOR_ARCHIVE
    if chain == ModelChain.TWO_MODELS:
        return RTMPOSE_ARCHIVES[pose_model], PERSON_DETECTOR_ARCHIVE
    return None, None


def nn_frame_type(archive: dai.NNArchive) -> dai.ImgFrame.Type:
    """The frame type the archive's model takes, off its config; BGR888i when it does not say."""
    try:
        name: str = str(archive.getConfig().model.inputs[0].preprocessing.daiType)
        return getattr(dai.ImgFrame.Type, name.split('.')[-1])
    except Exception as exc:
        logger.debug(f'archive names no frame type ({exc}): BGR888i')
        return dai.ImgFrame.Type.BGR888i


def check_keypoints(archive: dai.NNArchive) -> None:
    """Refuses a top-down pose model whose output is not the decoded points, by the archive's config."""
    outputs: dict[str, list[int]] = {str(o.name): list(o.shape or ()) for o in archive.getConfig().model.outputs}
    if outputs != {KEYPOINTS_OUTPUT: [1, NUM_KEYPOINTS, 3]}:
        raise ValueError(f"the pose model's output is not its points: {outputs}")
