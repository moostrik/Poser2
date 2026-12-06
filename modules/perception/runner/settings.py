from modules.settings import BaseSettings, Field

from .runtime import Runtime


class RunnerSettings(BaseSettings):
    """A runner's settings: the runtime its model runs on, the folders the model's files sit in, and its log switch."""

    runtime:     Field[Runtime] = Field(Runtime.TRT, access=Field.INIT, description="Runtime the model runs on")
    onnx_path:   Field[str]     = Field("data/models", access=Field.INIT, visible=False, description="ONNX model files directory")
    engine_path: Field[str]     = Field("data/models", access=Field.INIT, visible=False, description="TensorRT engines directory")
    verbose:     Field[bool]    = Field(False, access=Field.INIT, description="Log the model's run times")

    def model_file(self, name: str) -> str:
        """The file of the model `name` for the runtime in use."""
        if self.runtime is Runtime.ONNX:
            return f"{self.onnx_path}/{name}.onnx"
        return f"{self.engine_path}/{name}.trt"


class ScheduledRunnerSettings(RunnerSettings):
    """The settings of a runner that takes turns."""

    interval: Field[int] = Field(1, min=1, max=8, description="Frames from one run to the next: 1 every frame, 2 every other")
    offset:   Field[int] = Field(0, min=0, max=7, description="Frames the turn is shifted, to alternate with another model")
