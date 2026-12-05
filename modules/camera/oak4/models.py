"""The models on the OAK4 and its tracker: its model pipelines, each a list of its own compiled models, and their archives."""

import logging
from dataclasses import dataclass
from enum import IntEnum

import depthai as dai

logger = logging.getLogger(__name__)


class ModelPipeline(IntEnum):
    """The models that run on the OAK4 on the frames it delivers; every model pipeline but OFF finds the persons and tracks them.
    The detectors' parsers run no NMS: the suppression runs on the camera (`nms`)."""
    OFF =           0       # no model: frames only
    PERSONS =       1       # YOLO26n: boxes and their tracklets
    POSES_L =       2       # YOLO26n, then RTMPose-l on each picked player's crop
    POSES_M =       3       # YOLO26n, then RTMPose-m
    POSES_MASKS_L = 4       # YOLO26n-seg, its player masks, then RTMPose-l
    POSES_MASKS_M = 5       # YOLO26n-seg, its player masks, then RTMPose-m

    @property
    def poses(self) -> bool:
        """The model pipeline poses its players on the camera."""
        models: PipelineModels | None = PIPELINES.get(self)
        return models is not None and models.pose is not None


@dataclass(frozen=True)
class PipelineModels:
    """A model pipeline's archives in `data/models`: its detector's, and its pose model's on each player's crop, None without;
    `masks`, its detector gives each frame's mask. Each input size is read off its archive."""
    detector: str
    pose: str | None = None
    masks: bool = False


# Every archive is w8a16, compiled in the local modelconverter (OAK4.md); the pose models by `scripts/oak4_compile.py`.
YOLO26N_ARCHIVE: str =      'yolo26n_coco_640x512_rvc4.tar.xz'
YOLO26N_SEG_ARCHIVE: str =  'yolo26n_seg_coco_640x512_rvc4.tar.xz'
RTMPOSE_L_ARCHIVE: str =    'rtmpose_l_384x288_rvc4.tar.xz'
RTMPOSE_M_ARCHIVE: str =    'rtmpose_m_256x192_rvc4.tar.xz'

PIPELINES: dict[ModelPipeline, PipelineModels] = {
    ModelPipeline.PERSONS:       PipelineModels(YOLO26N_ARCHIVE),
    ModelPipeline.POSES_L:       PipelineModels(YOLO26N_ARCHIVE, RTMPOSE_L_ARCHIVE),
    ModelPipeline.POSES_M:       PipelineModels(YOLO26N_ARCHIVE, RTMPOSE_M_ARCHIVE),
    ModelPipeline.POSES_MASKS_L: PipelineModels(YOLO26N_SEG_ARCHIVE, RTMPOSE_L_ARCHIVE, masks=True),
    ModelPipeline.POSES_MASKS_M: PipelineModels(YOLO26N_SEG_ARCHIVE, RTMPOSE_M_ARCHIVE, masks=True),
}
DETECTOR_SIZE: tuple[int, int] = (640, 512)     # (width, height): the detectors' input, and their masks'
NUM_KEYPOINTS: int = 17                 # the points of every model pipeline's pose model, COCO's
KEYPOINTS_OUTPUT: str = 'keypoints'     # RTMPose's in its archives, (1, NUM_KEYPOINTS, 3): x and y normalized to the crop, and the score

TRACKER_TYPE: dai.TrackerType = dai.TrackerType.SHORT_TERM_IMAGELESS    # this chip has no ZERO_TERM_IMAGELESS, the `oakd` backend's type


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
