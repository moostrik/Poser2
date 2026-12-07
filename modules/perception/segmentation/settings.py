from modules.camera import StreamSettings
from modules.settings import BaseSettings, Field, Group

from ..runner import ScheduledRunnerSettings

PADDING_DESCRIPTION: str = "Margin added around the box before cropping (fraction of the box)"


class PersonSegmenterSettings(BaseSettings):
    """The person segmentation's settings (RVM): whether it runs, its crop's margin, its memory's reset, its run and
    its masks' readout."""

    enabled:        Field[bool] = Field(True, description="Run the segmentation; off, the players have no masks")
    padding:        Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05, description=PADDING_DESCRIPTION)
    reset_enabled:  Field[bool] = Field(True, description="Clear every player's mask memory each reset interval")
    reset_interval: Field[int]  = Field(60, min=1, access=Field.INIT, description="Batches between the memory's clears")
    runner:         Group[ScheduledRunnerSettings] = Group(ScheduledRunnerSettings, description="The segmentation's run")
    masks:          Group[StreamSettings] = Group(StreamSettings, description="The masks' rate and latency")

