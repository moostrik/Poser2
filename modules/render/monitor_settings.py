"""What every monitor's settings hold first: the viewers it is in and where it lies in their stacks."""

from modules.settings import BaseSettings, Field


class MonitorSettings(BaseSettings):
    """The viewers a monitor is in and its place in their stacks; a monitor with a look adds it."""
    viewers: Field[list[bool]] = Field([False, False], access=Field.READWRITE, description="The viewers it is shown in")
    z:       Field[int]        = Field(0, min=0, access=Field.READWRITE, description="Its place in a viewer's stack: a higher one lies over a lower one")
