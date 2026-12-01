"""What every monitor's settings hold first: whether it is on, the viewer it is in and where it lies in its stack."""

from enum import IntEnum

from modules.settings import BaseSettings, Field


class Viewer(IntEnum):
    """A viewer, by its number."""
    VIEWER_0 = 0
    VIEWER_1 = 1
    VIEWER_2 = 2
    VIEWER_3 = 3

    @property
    def label(self) -> str:
        """The panel's text for it: its number."""
        return str(self.value)


class MonitorSettings(BaseSettings):
    """The viewer a monitor is in and its place in its stack; a monitor with a look adds it."""
    enabled: Field[bool]   = Field(False, description="Shown in its viewer; switched on, it goes on top")
    viewer:  Field[Viewer] = Field(Viewer.VIEWER_0, width=24, description="The viewer it is in; moved to another, it goes on top")
    z:       Field[int]    = Field(0, min=0, access=Field.READWRITE, description="Its place in its viewer's stack: a higher one lies over a lower one")
