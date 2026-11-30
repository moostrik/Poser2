from dataclasses import dataclass

from ..engine import ModelWorkerSettings
from modules.pose import PoseModel
from modules.settings import Field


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


class PoseEstimatorSettings(ModelWorkerSettings):
    """The pose model's settings (RTMPose)."""

    enabled:   Field[bool]       = Field(True)
    pose_model: Field[PoseModel] = Field(PoseModel.RTMPOSE_L, access=Field.INIT, description="Pose model on the PC")
    max_players:  Field[int]        = Field(1, min=1, max=16, access=Field.INIT)
    dropped:    Field[int]        = Field(0, access=Field.READ, description="Batches replaced by a newer one before the model ran them")
    dropped_players: Field[int]   = Field(0, access=Field.READ, description="Players past the largest batch, handed on without points")

    @property
    def width(self) -> int:
        return _MODELS[self.pose_model].width

    @property
    def height(self) -> int:
        return _MODELS[self.pose_model].height

    @property
    def model(self) -> str:
        """The model's name; its file is `model_file(model)`."""
        return _MODELS[self.pose_model].name
