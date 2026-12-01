from dataclasses import dataclass

from ..engine import ModelWorkerSettings
from modules.pose import PoseModel
from modules.settings import BaseSettings, Field


@dataclass(frozen=True)
class _ModelInfo:
    """A pose model's name and its input's size."""
    name: str
    width: int
    height: int


# Each runs in FP16 with its head's norms in FP32, made from its FP32 original by `tools/models/convert_onnx_to_fp16.py`
_MODELS: dict[PoseModel, _ModelInfo] = {
    PoseModel.RTMPOSE_L: _ModelInfo("rtmpose-l_384x288_fp16", 288, 384),
    PoseModel.RTMPOSE_M: _ModelInfo("rtmpose-m_256x192_fp16", 192, 256),
}


class PoseModelSettings(BaseSettings):
    """The choice of the pose model, the PC's or the camera's, and its input's size."""

    pose_model: Field[PoseModel] = Field(PoseModel.RTMPOSE_L, access=Field.INIT, description="Pose model")

    @property
    def width(self) -> int:
        return _MODELS[self.pose_model].width

    @property
    def height(self) -> int:
        return _MODELS[self.pose_model].height


class PoseEstimatorSettings(PoseModelSettings, ModelWorkerSettings):
    """The settings of the pose model on the PC (RTMPose)."""

    enabled:   Field[bool]       = Field(True)
    max_players:  Field[int]        = Field(1, min=1, max=16, access=Field.INIT)

    @property
    def model(self) -> str:
        """The model's name; its file is `model_file(model)`."""
        return _MODELS[self.pose_model].name
