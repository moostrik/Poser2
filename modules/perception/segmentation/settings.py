from modules.settings import BaseSettings, Field, Widget

PADDING_DESCRIPTION: str = "Margin added around the box before cropping (fraction of the box)"


class PersonSegmenterSettings(BaseSettings):
    """The person segmentation's settings (RVM): its crop's margin and its memory's reset."""

    enabled:        Field[bool] = Field(True)
    padding:        Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05, description=PADDING_DESCRIPTION)
    reset_enabled:  Field[bool] = Field(True, description="Clear every player's mask memory each reset interval")
    reset_interval: Field[int]  = Field(60, min=1, access=Field.INIT, description="Batches between the memory's clears")


class CameraSegmenterSettings(BaseSettings):
    """The segmentation of a camera that finds its players' masks: its crop's margin and the guided filter that moves a
    mask's edge onto the picture's."""

    enabled:  Field[bool]  = Field(True)
    padding:  Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05, description=PADDING_DESCRIPTION)
    radius:   Field[int]   = Field(8, min=4, max=32, step=4, description="Guided filter's window radius on the crop (pixels)")
    epsilon:  Field[float] = Field(0.001, min=0.0001, max=0.1, widget=Widget.log_slider, description="Guided filter's regularization: higher follows weaker picture edges less")
