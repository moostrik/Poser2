"""The PC's models: each kind's enum, and per model a card with its files' name, its input's size and its output's
layout. An app picks its models in code and hands each to its model class; the camera's compiled models are the
camera backend's own."""

from dataclasses import dataclass
from enum import IntEnum


@dataclass(frozen=True)
class ModelCard:
    """A network on the PC: its files, `<name>.onnx` and `<name>.trt`, and its input's width and height (pixels)."""
    name: str
    width: int
    height: int

    @property
    def aspect_ratio(self) -> float:
        """Its input's width over its height."""
        return self.width / self.height


class BoxLayout(IntEnum):
    """How a person detector's output gives a box."""
    CENTER = 0          # center x, center y, width, height: YOLOv8
    CORNERS = 1         # x0, y0, x1, y1: YOLO26's one-to-one head


@dataclass(frozen=True)
class PersonDetectorCard(ModelCard):
    """A person detector: its network, its boxes' layout, and with `masks` each box's mask (YOLO26-seg's coefficients
and prototypes, `tools/models/export_yolo_to_onnx.py`)."""
    layout: BoxLayout
    masks: bool = False


@dataclass(frozen=True)
class FaceDetectorCard:
    """A face detector's two networks: the faces' boxes and points, and the landmarks of each face's crop."""
    detection: ModelCard
    landmarks: ModelCard


class PersonDetectorModel(IntEnum):
    """The person detectors, each the camera's at its size: YOLOv8n the OAK-D's, YOLO26n and YOLO26n-seg the OAK4's."""
    YOLOV8N = 0
    YOLO26N = 1
    YOLO26N_SEG = 2

    @property
    def card(self) -> PersonDetectorCard:
        return PERSON_DETECTOR_CARDS[self]


class PoseDetectorModel(IntEnum):
    """RTMPose in two sizes."""
    RTMPOSE_L = 0
    RTMPOSE_M = 1

    @property
    def card(self) -> ModelCard:
        return POSE_DETECTOR_CARDS[self]


class PersonSegmenterModel(IntEnum):
    """Robust Video Matting."""
    RVM = 0

    @property
    def card(self) -> ModelCard:
        return PERSON_SEGMENTER_CARDS[self]


class FaceDetectorModel(IntEnum):
    """SCRFD with the 106-point landmarks (insightface antelopev2)."""
    SCRFD_10G = 0

    @property
    def card(self) -> FaceDetectorCard:
        return FACE_DETECTOR_CARDS[self]


PERSON_DETECTOR_CARDS: dict[PersonDetectorModel, PersonDetectorCard] = {
    PersonDetectorModel.YOLOV8N: PersonDetectorCard('yolov8n_coco_512x448', 512, 448, BoxLayout.CENTER),
    PersonDetectorModel.YOLO26N: PersonDetectorCard('yolo26n_coco_640x512_fp16', 640, 512, BoxLayout.CORNERS),
    PersonDetectorModel.YOLO26N_SEG: PersonDetectorCard('yolo26n_seg_coco_640x512_fp16', 640, 512, BoxLayout.CORNERS, masks=True),
}

# Each runs in FP16 with its head's norms in FP32, made from its FP32 original by `tools/models/convert_onnx_to_fp16.py`
POSE_DETECTOR_CARDS: dict[PoseDetectorModel, ModelCard] = {
    PoseDetectorModel.RTMPOSE_L: ModelCard('rtmpose-l_384x288_fp16', 288, 384),
    PoseDetectorModel.RTMPOSE_M: ModelCard('rtmpose-m_256x192_fp16', 192, 256),
}

# The network's size; it takes the crop at the crop's size, and its refiner brings the matte back to it
PERSON_SEGMENTER_CARDS: dict[PersonSegmenterModel, ModelCard] = {
    PersonSegmenterModel.RVM: ModelCard('rvm_mobilenetv3_640x480_fp16', 480, 640),
}

FACE_DETECTOR_CARDS: dict[FaceDetectorModel, FaceDetectorCard] = {
    FaceDetectorModel.SCRFD_10G: FaceDetectorCard(detection=ModelCard('scrfd_10g_bnkps', 640, 640),
                                                  landmarks=ModelCard('2d106det', 192, 192)),
}
