"""The models on the OAK4 and its tracker: their archives in the repository's models folder, and what the stages read
off them. Each input size is read off its archive."""

from pathlib import Path
import logging

import depthai as dai

logger = logging.getLogger(__name__)


MODELS: Path = Path(__file__).resolve().parents[4] / 'data' / 'models'     # the repository's models folder

# Every archive is w8a16, compiled in the local modelconverter (OAK4.md); the pose models by `scripts/oak4_compile.py`.
# The detectors' parsers run no NMS: the suppression runs on the camera (`nms`).
YOLO26N_ARCHIVE: str =      'yolo26n_coco_640x512_rvc4.tar.xz'          # boxes
YOLO26N_SEG_ARCHIVE: str =  'yolo26n_seg_coco_640x512_rvc4.tar.xz'      # boxes and each frame's mask
RTMPOSE_L_ARCHIVE: str =    'rtmpose_l_384x288_rvc4.tar.xz'             # the pose on a player's crop
RTMPOSE_M_ARCHIVE: str =    'rtmpose_m_256x192_rvc4.tar.xz'
ARCHIVES: tuple[str, ...] = (YOLO26N_ARCHIVE, YOLO26N_SEG_ARCHIVE, RTMPOSE_L_ARCHIVE, RTMPOSE_M_ARCHIVE)
DETECTOR_SIZE: tuple[int, int] = (640, 512)     # (width, height): the detectors' input, and their masks'
NUM_KEYPOINTS: int = 17                 # the points of every pose model, COCO's
KEYPOINTS_OUTPUT: str = 'keypoints'     # RTMPose's in its archives, (1, NUM_KEYPOINTS, 3): x and y normalized to the crop, and the score

TRACKER_TYPE: dai.TrackerType = dai.TrackerType.SHORT_TERM_IMAGELESS    # this chip has no ZERO_TERM_IMAGELESS, the `oakd` backend's type


def input_size(archive: dai.NNArchive) -> tuple[int, int]:
    """The (width, height) the archive's model takes, off its config."""
    size: tuple[int, int] | None = archive.getInputSize()
    if size is None:
        raise ValueError('the archive names no input size')
    return size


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
