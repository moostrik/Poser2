"""The viewers and what each shows: the stack of monitors whose switch for it is on, in their order."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from modules.settings import BaseSettings, Field
from .layer_base import LayerBase
from .monitor_settings import MonitorSettings

OUTPUT_VIEWER: int = 0     # the output's viewer: what the other windows show and the screen recording records


class ViewersSettings(BaseSettings):
    """The viewers side by side in the main window; viewer 0 is the output."""
    num_viewers: Field[int]        = Field(2, min=1, max=8, access=Field.INIT, description="Number of viewers")
    enabled:     Field[list[bool]] = Field([True, True], access=Field.READWRITE, description="Each viewer's panel in the main window; viewer 0 alone fills it")


@dataclass(frozen=True, eq=False)
class Monitor:
    """A layer that viewers show: each camera's, its place in the chain, its number within its stage, its settings."""
    place: int
    number: int
    settings: MonitorSettings
    layers: dict[int, LayerBase] = field(default_factory=dict)

    @property
    def order(self) -> tuple[int, int, int]:
        """Its order in a stack: by z, then the chain's order, then its number."""
        return self.settings.z, self.place, self.number


def fit_switches(switches: Sequence[bool], count: int) -> list[bool]:
    """`switches` at `count` entries: a missing one is off, the ones beyond are left out."""
    return (list(switches) + [False] * count)[:count]


class Viewers:
    """`monitors`, in the chain's order, in `settings.num_viewers` viewers: `update` takes the switches and the order
    from the settings."""

    def __init__(self, settings: ViewersSettings, monitors: Sequence[Monitor]) -> None:
        self.settings: ViewersSettings = settings
        self.monitors: list[Monitor] = list(monitors)
        self.stacks: list[list[Monitor]] = []       # each viewer's monitors, the lowest first
        self.panels: list[int] = []                 # the viewers that have a panel in the main window
        self.shown: list[Monitor] = []              # the monitors of the output and the panels, in the chain's order
        self.update()

    def update(self) -> None:
        """The stacks as the settings have them now; a list of switches of another length is fit to the viewers."""
        count: int = self.settings.num_viewers
        enabled: list[bool] = fit_switches(self.settings.enabled, count)
        if enabled != self.settings.enabled:
            self.settings.enabled = enabled
        self.stacks = [[] for _ in range(count)]
        for monitor in sorted(self.monitors, key=lambda monitor: monitor.order):
            switches: list[bool] = fit_switches(monitor.settings.viewers, count)
            if switches != monitor.settings.viewers:
                monitor.settings.viewers = switches
            for viewer, on in enumerate(switches):
                if on:
                    self.stacks[viewer].append(monitor)
        self.panels = [viewer for viewer in range(count) if enabled[viewer]]
        shown: set[Monitor] = {monitor for viewer in {OUTPUT_VIEWER, *self.panels} for monitor in self.stacks[viewer]}
        self.shown = [monitor for monitor in self.monitors if monitor in shown]
