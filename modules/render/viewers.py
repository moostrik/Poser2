"""The viewers and what each shows: the stack of its monitors that are on, in their order."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol

from modules.settings import BaseSettings, Field, Widget
from .layer_base import LayerBase
from .monitor_settings import MonitorSettings, Viewer

OUTPUT_VIEWER: Viewer = Viewer.VIEWER_0     # the output's viewer: what the other windows show and the screen recording records
SHOW_Z: int = -1                            # the show's z, under every other monitor's


class ViewerCount(IntEnum):
    """How many viewers there are."""
    VIEWERS_1 = 1
    VIEWERS_2 = 2
    VIEWERS_3 = 3
    VIEWERS_4 = 4

    @property
    def label(self) -> str:
        """The panel's text for it: the number."""
        return str(self.value)


class ViewersSettings(BaseSettings):
    """The viewers side by side in the main window; viewer 0 is the output."""
    num_viewers: Field[ViewerCount] = Field(ViewerCount.VIEWERS_2, width=24, description="Number of viewers")
    monitors:    Field[list[str]]   = Field([""], access=Field.READ, visible=False, description="The monitors' settings by their paths, in the chain's order")
    enabled:     Field[list[bool]]  = Field([True] * len(Viewer), access=Field.READWRITE, widget=Widget.viewer_stacks, options=monitors, count=num_viewers,
                                            description="The viewer's panel in the main window; viewer 0 alone fills it")


@dataclass(frozen=True, eq=False, kw_only=True)
class Monitor(ABC):
    """A layer that viewers show: each camera's, its place in the chain, its number within its stage."""
    place: int
    number: int = 0
    layers: dict[int, LayerBase] = field(default_factory=dict)

    @property
    @abstractmethod
    def z(self) -> int:
        """Its place in a viewer's stack: a higher one lies over a lower one."""

    @abstractmethod
    def is_in(self, viewer: int) -> bool:
        """Whether `viewer` shows it."""

    @property
    def order(self) -> tuple[int, int, int]:
        """Its order in a stack: by z, then the chain's order, then its number."""
        return self.z, self.place, self.number


@dataclass(frozen=True, eq=False, kw_only=True)
class PlacedMonitor(Monitor):
    """A monitor its settings place: in which viewer, and where in its stack."""
    settings: MonitorSettings

    @property
    def z(self) -> int:
        return self.settings.z

    def is_in(self, viewer: int) -> bool:
        return viewer == self.viewer

    @property
    def viewer(self) -> Viewer | None:
        """The viewer it is in; None while it is off."""
        return self.settings.viewer if self.settings.enabled else None


class HasShow(Protocol):
    """The settings with the show's switch."""
    show: Field[bool]


@dataclass(frozen=True, eq=False, kw_only=True)
class ShowMonitor(Monitor):
    """The show as a monitor: in the output's viewer alone, while its switch is on, under every other monitor."""
    settings: HasShow

    @property
    def z(self) -> int:
        return SHOW_Z

    def is_in(self, viewer: int) -> bool:
        return viewer == OUTPUT_VIEWER and bool(self.settings.show)


def fit_switches(switches: Sequence[bool], count: int) -> list[bool]:
    """`switches` at `count` entries: a missing one is off, the ones beyond are left out."""
    return (list(switches) + [False] * count)[:count]


class Viewers:
    """`monitors`, in the chain's order, in `settings.num_viewers` viewers: `update` takes their viewers and their order
    from the settings, and puts a monitor that came into a viewer since the last update on top of its stack."""

    def __init__(self, settings: ViewersSettings, monitors: Sequence[Monitor]) -> None:
        self.settings: ViewersSettings = settings
        self.monitors: list[Monitor] = list(monitors)
        self.stacks: list[list[Monitor]] = []       # each viewer's monitors, the lowest first
        self.panels: list[int] = []                 # the viewers that have a panel in the main window
        self.shown: list[Monitor] = []              # the monitors of the output and the panels, in the chain's order
        self._placed: list[PlacedMonitor] = [monitor for monitor in self.monitors if isinstance(monitor, PlacedMonitor)]
        self._last: dict[PlacedMonitor, tuple[Viewer | None, int]] = self._places()     # at the last update
        self.update()

    def update(self) -> None:
        """The stacks as the settings have them now; a list of switches of another length is fit to the viewers, a z
        under 0 is raised to it."""
        enabled: list[bool] = fit_switches(self.settings.enabled, len(Viewer))
        if enabled != self.settings.enabled:
            self.settings.enabled = enabled
        for monitor in self._placed:
            if monitor.settings.z < 0:
                monitor.settings.z = 0
        self._raise_moved()
        count: int = self.settings.num_viewers
        ordered: list[Monitor] = sorted(self.monitors, key=lambda monitor: monitor.order)
        self.stacks = [[monitor for monitor in ordered if monitor.is_in(viewer)] for viewer in range(count)]
        self.panels = [viewer for viewer in range(count) if enabled[viewer]]
        shown: set[Monitor] = {monitor for viewer in {OUTPUT_VIEWER, *self.panels} for monitor in self.stacks[viewer]}
        self.shown = [monitor for monitor in self.monitors if monitor in shown]

    def _places(self) -> dict[PlacedMonitor, tuple[Viewer | None, int]]:
        """Each monitor's viewer and z."""
        return {monitor: (monitor.viewer, monitor.z) for monitor in self._placed}

    def _raise_moved(self) -> None:
        """The monitors that came into a viewer since the last update, on top of its stack; in their own order when
        there are more. Where a z changed as well, a settings file was loaded, and its z's stand."""
        places: dict[PlacedMonitor, tuple[Viewer | None, int]] = self._places()
        if all(z == self._last[monitor][1] for monitor, (_, z) in places.items()):
            moved: list[PlacedMonitor] = [monitor for monitor, (viewer, _) in places.items()
                                          if viewer is not None and viewer != self._last[monitor][0]]
            for monitor in sorted(moved, key=lambda monitor: monitor.order):
                others: list[int] = [other.z for other in self._placed if other is not monitor and other.viewer == monitor.viewer]
                monitor.settings.z = max(others, default=SHOW_Z) + 1
            places = self._places()
        self._last = places
