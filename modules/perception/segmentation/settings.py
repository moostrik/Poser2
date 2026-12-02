from modules.settings import BaseSettings, Field, Widget

from ..engine import ScheduledWorkerSettings


class SegmenterSettings(ScheduledWorkerSettings):
    """The person segmentation's settings (RVM)."""

    max_players:    Field[int]  = Field(1, min=1, max=16, access=Field.INIT)
    enabled:        Field[bool] = Field(True)
    reset_enabled:  Field[bool] = Field(True, description="Clear every player's mask memory each reset interval")
    reset_interval: Field[int]  = Field(60, min=1, access=Field.INIT, description="Batches between the memory's clears")


class CameraSegmenterSettings(BaseSettings):
    """The segmentation of a camera that finds its players' masks: the guided filter that moves a mask's edge onto
    the picture's."""

    enabled:  Field[bool]  = Field(True)
    radius:   Field[int]   = Field(8, min=4, max=32, step=4, description="Guided filter's window radius on the crop (pixels)")
    epsilon:  Field[float] = Field(0.001, min=0.0001, max=0.1, widget=Widget.log_slider, description="Guided filter's regularization: higher follows weaker picture edges less")
