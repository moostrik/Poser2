"""The viewers and what each shows: the monitors in its list, a layer stack with the list's first at the bottom."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum

from modules.settings import BaseSettings
from .layer_base import LayerBase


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

    @property
    def list_name(self) -> str:
        """The name of its list in `ViewersSettings`."""
        return f"viewer_{self.value}"


OUTPUT_VIEWER: Viewer = Viewer.VIEWER_0     # the output's viewer: what the other windows show and the screen recording records


class ViewersSettings(BaseSettings):
    """The viewers side by side in the main window, each a list of monitors in draw order, the bottom layer first:
    `viewer_0`, the output, to `viewer_3`. An app declares the four lists, typed on its enum of monitors (`Widget.layer_list`)."""


@dataclass(frozen=True, eq=False, kw_only=True)
class Monitor:
    """A layer that viewers show: each camera's, and its place in the app's chain."""
    place: int
    layers: dict[int, LayerBase] = field(default_factory=dict)


class Viewers[M: IntEnum]:
    """The app's `monitors`, by their enum member, in the chain's order, in the lists of `settings`: `update` takes
    each viewer's stack from its list. A monitor can be in several lists: it is drawn in each, and is in `shown`
    once. A monitor twice in one list is drawn once, at its first place."""

    def __init__(self, settings: ViewersSettings, monitors: Mapping[M, Monitor]) -> None:
        self.settings: ViewersSettings = settings
        self.monitors: dict[M, Monitor] = dict(monitors)
        self.stacks: list[list[Monitor]] = []       # each viewer's monitors, the lowest first
        self.panels: list[int] = []                 # the viewers used: viewer 0 and each with a monitor
        self.shown: list[Monitor] = []              # the monitors in a viewer, in the chain's order
        self.update()

    def update(self) -> None:
        """The stacks as the lists have them now."""
        placed: set[M] = set()
        self.stacks = []
        for viewer in Viewer:
            names: list[M] = list(dict.fromkeys(name for name in getattr(self.settings, viewer.list_name) if name in self.monitors))
            placed.update(names)
            self.stacks.append([self.monitors[name] for name in names])
        self.panels = [viewer for viewer in Viewer if viewer == OUTPUT_VIEWER or self.stacks[viewer]]
        self.shown = [monitor for name, monitor in self.monitors.items() if name in placed]
