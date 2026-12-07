"""The 2D fluid whose density fades by a fade time handed in each tick, its player's motion's."""

from modules.flow import Fluid2D


class MotionFadeFluid2D(Fluid2D):
    """`Fluid2D` whose density fades by `fade_time`, set each tick, instead of `density.fade_time`."""

    fade_time: float = 0.0     # s: the density's fade; 0 holds it

    def _advect_density(self) -> None:
        """The density carried one step by the projected velocity by `density.advection` (`density.advection_scale`),
        faded by `fade_time`, evaporated and guarded."""
        density = self.settings.density
        self._carry(self._density_fbo, self._density_scratch, self._velocity_fbo, self._density_obstacle_fbo,
                    self._dt * density.advection_scale, self._calculate_dissipation(self._dt, self.fade_time),
                    density.advection, density.limiter, self._evaporation(self._dt, density.evaporation_time),
                    density.evaporation_knee, 0, self._guard_slot('density'))
