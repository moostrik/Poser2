"""The 2D fluid layer of one screen, its density fading by its player's motion."""

from modules.flow import Domain
from modules import render

from .motion_fade_fluid_2d import MotionFadeFluid2D


class MotionFadeFluid2DLayer(render.Fluid2DLayer):
    """`render.Fluid2DLayer` that runs a `MotionFadeFluid2D`, whose density fades by the time `set_fade_time` stores."""

    def __init__(self, settings: render.Fluid2DLayerSettings, domain: Domain) -> None:
        super().__init__(settings, domain)
        self._fluid: MotionFadeFluid2D = MotionFadeFluid2D(settings, domain)

    def set_fade_time(self, seconds: float) -> None:
        """Store the density's fade time for the next step; 0 holds it."""
        self._fluid.fade_time = seconds
