"""The viewports and what each shows: the monitors in its list, a layer stack with the list's first at the bottom, and
whether it is on in the main window."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum

from modules.settings import BaseSettings, Field
from .layer_base import LayerBase


class Viewport(IntEnum):
    """A viewport, by its number."""
    VIEWPORT_0 = 0
    VIEWPORT_1 = 1
    VIEWPORT_2 = 2
    VIEWPORT_3 = 3

    @property
    def label(self) -> str:
        """The panel's text for it: its number."""
        return str(self.value)

    @property
    def group_name(self) -> str:
        """The name of its group in `ViewportsSettings`."""
        return f"viewport_{self.value}"


class MonitorKind(IntEnum):
    """A kind of monitor a viewport can show more than once: an app's monitors of one kind are its slots, each with
    its own settings."""
    PERCEPTION = 0
    VIEW = 1
    COLOR = 2
    MOTION = 3
    BRIDGE = 4
    FLUID = 5
    POSE = 6


OUTPUT_VIEWPORT: Viewport = Viewport.VIEWPORT_0     # the output's viewport: what the other windows show and the screen recording records


class ViewportSettings(BaseSettings):
    """A viewport: whether it is on in the main window, and its `layers`, a list of monitors in draw order, the bottom
    layer first, which an app declares, typed on its enum of monitors (`Widget.layer_list`)."""
    enabled: Field[bool] = Field(True, description="Shown in the main window")


class ViewportsSettings(BaseSettings):
    """The viewports side by side in the main window: `viewport_0`, the output, to `viewport_3`, each a group of an
    app's `ViewportSettings`."""


@dataclass(frozen=True, eq=False, kw_only=True)
class Monitor:
    """A layer that viewports show: each camera's, and its place in the app's chain."""
    place: int
    layers: dict[int, LayerBase] = field(default_factory=dict)


class Viewports[M: IntEnum]:
    """The app's `monitors`, by their enum member, in the chain's order, in the viewports' lists of `settings`: `update`
    takes each viewport's stack from its list. The main window shows each viewport that is on and holds a monitor
    (`panels`); the output's stack is drawn for the other windows and the recording whether it is on or not. A monitor
    can be in several lists: it is drawn in each, and is in `shown` once. A monitor twice in one list is drawn once,
    at its first place."""

    def __init__(self, settings: ViewportsSettings, monitors: Mapping[M, Monitor]) -> None:
        self.settings: ViewportsSettings = settings
        self.monitors: dict[M, Monitor] = dict(monitors)
        self.stacks: list[list[Monitor]] = []       # each viewport's monitors, the lowest first
        self.panels: list[int] = []                 # the viewports in the main window: each on and with a monitor
        self.shown: list[Monitor] = []              # the monitors drawn: the output's and those in a viewport that is on, in the chain's order
        self.update()

    def update(self) -> None:
        """The stacks as the lists have them now."""
        placed: set[M] = set()
        self.stacks = []
        self.panels = []
        for viewport in Viewport:
            group = getattr(self.settings, viewport.group_name)
            names: list[M] = list(dict.fromkeys(name for name in group.layers if name in self.monitors))
            self.stacks.append([self.monitors[name] for name in names])
            if group.enabled and names:
                self.panels.append(viewport)
            if group.enabled or viewport == OUTPUT_VIEWPORT:
                placed.update(names)
        self.shown = [monitor for name, monitor in self.monitors.items() if name in placed]
