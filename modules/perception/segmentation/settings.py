from modules.settings import Field

from ..engine import ScheduledWorkerSettings


class SegmenterSettings(ScheduledWorkerSettings):
    """The person segmentation's settings (RVM)."""

    max_players:    Field[int]  = Field(1, min=1, max=16, access=Field.INIT)
    enabled:        Field[bool] = Field(True)
    reset_enabled:  Field[bool] = Field(True, description="Clear every player's mask memory each reset interval")
    reset_interval: Field[int]  = Field(60, min=1, access=Field.INIT, description="Batches between the memory's clears")
