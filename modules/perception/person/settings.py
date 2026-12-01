"""The PC detector's settings: whether the app builds it, the runtime the other models have, and the two thresholds the
device detector has."""

from modules.settings import BaseSettings, Field

from ..engine import ModelType, ModelWorkerSettings


class PersonDetectorThresholdSettings(BaseSettings):
    """A person detector's two thresholds, the PC's or the camera's."""

    confidence:  Field[float] = Field(0.5, min=0.0, max=1.0, step=0.05, description="Minimum person score")
    overlap:     Field[float] = Field(0.5, min=0.0, max=1.0, step=0.05, description="Boxes overlapping more than this (IoU) are one person")


class PersonDetectorSettings(PersonDetectorThresholdSettings, ModelWorkerSettings):
    """The PC detector: a YOLO person detector on the host, live and in playback, in place of the camera's own."""

    model_type:  Field[ModelType]  = Field(ModelType.ONNX, access=Field.INIT, description="Runtime the model runs on")
    interval:    Field[int]   = Field(1, min=1, max=8, description="Frames from one run to the next: 1 every frame, 2 every other")
    offset:      Field[int]   = Field(0, min=0, max=7, description="Frames the turn is shifted, to alternate with the pose")


class OptionalPersonDetectorSettings(PersonDetectorSettings):
    """The PC detector of an app whose cameras detect unless it is switched on."""

    enabled:     Field[bool]  = Field(False, access=Field.INIT, description="Find the players on the PC, live and in playback (restart to switch)")
