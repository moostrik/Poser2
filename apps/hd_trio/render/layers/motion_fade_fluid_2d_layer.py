"""The 2D fluid layer of one screen, its density fading by its player's motion."""

from modules.flow import Domain
from modules import render

from ...settings import MotionFadeFluid2DLayerSettings
from .motion_fade_fluid_2d import MotionFadeFluid2D


class MotionFadeFluid2DLayer(render.Fluid2DLayer):
    """`render.Fluid2DLayer` that runs a `MotionFadeFluid2D`, whose density fades by its player's motion, as `set_motion`
    stores it."""

    def __init__(self, settings: MotionFadeFluid2DLayerSettings, domain: Domain) -> None:
        super().__init__(settings, domain)
        self.settings: MotionFadeFluid2DLayerSettings = settings
        self._fluid: MotionFadeFluid2D = MotionFadeFluid2D(settings, domain)

    @property
    def fade_time(self) -> float:
        """The density's fade time for the next step (s)."""
        return self._fluid.fade_time

    def set_motion(self, motion: float) -> None:
        """Store the player's motion (0 to 1) for the next step: the density fades from `fade_time_still` at rest to
        `fade_time_moving` at full motion, along the motion squared."""
        still: float = self.settings.fade_time_still
        self._fluid.fade_time = still - motion ** 2 * (still - self.settings.fade_time_moving)
