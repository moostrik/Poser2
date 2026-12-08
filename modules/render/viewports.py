"""The viewports and what each shows: the monitors in its list, a layer stack with the list's first at the bottom, and
whether it is on in the main window."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import NamedTuple

from modules.settings import BaseSettings, Field, SettingsList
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
    """A viewport: whether it is on in the main window, and its `layers`, its monitors in draw order, the bottom layer
    first, which an app declares: a `GroupList` of its monitors' kinds, or, until the app moves, a list of its enum of
    monitor slots (`Widget.layer_list`)."""
    enabled: Field[bool] = Field(True, description="Shown in the main window")


class EmptyLayerSettings(BaseSettings):
    """The settings of a monitor that has none: a layer of the chain it shows as it is (the final picture)."""


class ViewportsSettings(BaseSettings):
    """The viewports side by side in the main window: `viewport_0`, the output, to `viewport_3`, each a group of an
    app's `ViewportSettings`."""


@dataclass(frozen=True, eq=False, kw_only=True)
class Monitor:
    """A layer that viewports show: each camera's, and its place in the app's chain. *owned*: its layers are its own,
    made for it, and go with it; else they are the chain's (the final picture), which the render keeps."""
    place: int
    layers: dict[int, LayerBase] = field(default_factory=dict)
    owned: bool = True


class ViewportChanges(NamedTuple):
    """The monitors an update made, which the render allocates, and those whose child went, which it deallocates."""
    added: list[Monitor]
    removed: list[Monitor]


MakeMonitor = Callable[[Enum, BaseSettings], Monitor]
"""An app's monitor for a group list's child: its kind and its settings."""


class Viewports:
    """The monitors of each viewport's group list, made by the app's *make* for each child (`MakeMonitor`) and kept by
    the child's id: `update` takes each viewport's stack from its list, the list's first at the bottom, and makes a
    monitor for a child that is new, or that a load made again. The main window shows each viewport that is on and
    holds a monitor (`panels`); the output's stack is drawn for the other windows and the recording whether it is on
    or not. `shown` holds the monitors drawn, the output's and those of a viewport that is on, in the chain's order.
    It reads the lists as copies (`SettingsList.items`), so it runs on the render's tick while the panel changes them."""

    def __init__(self, settings: ViewportsSettings, make: MakeMonitor) -> None:
        self.settings: ViewportsSettings = settings
        self.make: MakeMonitor = make
        self.monitors: dict[str, Monitor] = {}      # by the child's id
        self._children: dict[str, BaseSettings] = {}    # the child each monitor was made for
        self.stacks: list[list[Monitor]] = []       # each viewport's monitors, the lowest first
        self.panels: list[int] = []                 # the viewports in the main window: each on and with a monitor
        self.shown: list[Monitor] = []
        self.update()

    def update(self) -> ViewportChanges:
        """The stacks as the lists have them now; the monitors made and gone since the last update."""
        monitors: dict[str, Monitor] = {}
        children: dict[str, BaseSettings] = {}
        added: list[Monitor] = []
        placed: list[Monitor] = []
        self.stacks = []
        self.panels = []
        for viewport in Viewport:
            group = getattr(self.settings, viewport.group_name)
            layers: SettingsList = group.layers
            stack: list[Monitor] = []
            for child_id, kind, child in layers.items():
                monitor: Monitor | None = self.monitors.get(child_id)
                if monitor is None or self._children.get(child_id) is not child:
                    monitor = self.make(kind, child)
                    added.append(monitor)
                monitors[child_id], children[child_id] = monitor, child
                stack.append(monitor)
            self.stacks.append(stack)
            if group.enabled and stack:
                self.panels.append(viewport)
            if group.enabled or viewport == OUTPUT_VIEWPORT:
                placed += stack
        removed: list[Monitor] = [monitor for child_id, monitor in self.monitors.items()
                                  if monitors.get(child_id) is not monitor]
        self.monitors, self._children = monitors, children
        self.shown = sorted(placed, key=lambda monitor: monitor.place)
        return ViewportChanges(added, removed)


class SlotViewports[M: IntEnum]:
    """`Viewports` for an app whose viewports hold a fixed pool of monitor slots, a list of its enum each. The app's `monitors`, by their enum member, in the chain's order, in the viewports' lists of `settings`: `update`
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
