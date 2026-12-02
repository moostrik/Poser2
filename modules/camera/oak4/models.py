"""The models on the OAK4 and its tracker: which chain runs, and their archives."""

import logging
from enum import IntEnum

import depthai as dai

from modules.pose import PoseModel, NUM_KEYPOINTS

from .. import ModelChain

logger = logging.getLogger(__name__)


class DetectorModel(IntEnum):
    """The chain's person detector."""
    YOLOV8N =       0       # boxes
    YOLO26N_SEG =   1       # boxes and each one's mask, in the two-model chain only; its parser runs no NMS


# The chains' archives in `data/models`: DETECTOR the detector, TWO_MODELS the detector and RTMPose (`PoseModel`) on
# each player's crop.

DETECTOR_ARCHIVES: dict[DetectorModel, str] = {
    DetectorModel.YOLOV8N:     'yolov8n_coco_640x512_rvc4.tar.xz',      # compiled through HubAI: the zoo has no 5:4 size
    DetectorModel.YOLO26N_SEG: 'yolo26n_seg_coco_640x512_rvc4.tar.xz',  # w8a16, compiled in the local modelconverter (OAK4.md)
}
DETECTOR_SIZE: tuple[int, int] = (640, 512)     # (width, height): every detector archive's input, and its masks'
RTMPOSE_ARCHIVES: dict[PoseModel, str] = {      # compiled by `scripts/oak4_compile.py`
    PoseModel.RTMPOSE_L: 'rtmpose_l_384x288_rvc4.tar.xz',
    PoseModel.RTMPOSE_M: 'rtmpose_m_256x192_rvc4.tar.xz',
}
KEYPOINTS_OUTPUT: str = 'keypoints'     # RTMPose's in its archives, (1, 17, 3): x and y normalized to the crop, and the score

TRACKER_TYPE: dai.TrackerType = dai.TrackerType.SHORT_TERM_IMAGELESS    # this chip has no ZERO_TERM_IMAGELESS, the `oakd` backend's type


def model_archives(chain: ModelChain, pose_model: PoseModel,
                   detector_model: DetectorModel = DetectorModel.YOLOV8N) -> tuple[str | None, str | None]:
    """The (pose, detector) archive names of a chain, the two-model chain's pose model `pose_model`, its detector
    `detector_model`."""
    if chain == ModelChain.DETECTOR:
        return None, DETECTOR_ARCHIVES[detector_model]
    if chain == ModelChain.TWO_MODELS:
        return RTMPOSE_ARCHIVES[pose_model], DETECTOR_ARCHIVES[detector_model]
    return None, None


def require_detector(chain: ModelChain, detector_model: DetectorModel) -> None:
    """Refuses a detector the chain does not run: YOLO26N_SEG's masks are the picked players', which only the two-model
    chain picks."""
    if detector_model == DetectorModel.YOLO26N_SEG and chain != ModelChain.TWO_MODELS:
        raise ValueError(f'the OAK4: detector_model YOLO26N_SEG runs in model_chain TWO_MODELS only, not {chain.name}')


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
