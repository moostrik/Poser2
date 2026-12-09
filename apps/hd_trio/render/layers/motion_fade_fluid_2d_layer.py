"""The 2D fluid layer of one screen, its density fading by its player's motion."""

from dataclasses import dataclass

from modules.flow import Domain
from modules import render

from ...settings import MotionFadeFluid2DLayerSettings
from .motion_fade_fluid_2d import MotionFadeFluid2D


@dataclass
class MotionFadeFluid2DInput(render.FluidInput):
    """What the fluid takes this tick: `dt`, its injections, and its player's motion (0 to 1)."""
    motion: float = 0.0


class MotionFadeFluid2DLayer(render.Fluid2DLayer):
    """`render.Fluid2DLayer` that runs a `MotionFadeFluid2D`, whose density fades by its player's motion: from
    `fade_time_still` at rest to `fade_time_moving` at full motion, along the motion squared. It takes a
    `MotionFadeFluid2DInput`."""

    def __init__(self, settings: MotionFadeFluid2DLayerSettings, domain: Domain) -> None:
        super().__init__(settings, domain)
        self.settings: MotionFadeFluid2DLayerSettings = settings
        self._fluid: MotionFadeFluid2D = MotionFadeFluid2D(settings, domain)

    @property
    def fade_time(self) -> float:
        """The density's fade time of the last step (s)."""
        return self._fluid.fade_time

    def _update(self) -> None:
        input = self._input
        if isinstance(input, MotionFadeFluid2DInput):
            still: float = self.settings.fade_time_still
            self._fluid.fade_time = still - input.motion ** 2 * (still - self.settings.fade_time_moving)
        super()._update()
