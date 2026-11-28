"""Pose chase interpolation filters for smooth motion interpolation.

Provides perpetual chase interpolation for angles, points, and deltas with
proper handling of circular values and coordinate clamping. Uses dual-frequency
architecture: process() at input rate, update() at render rate.

Thread Safety:
--------------
Designed for multi-threaded operation:
- Input thread: Calls process() at ~30 FPS
- Main thread: Calls update() at 60+ FPS

VectorChaseInterpolator classes are NOT thread-safe. ChaseInterpolator
serializes all access using a lock to prevent concurrent set_target() and update() calls
and makes sure the last_pose always corresponds to interpolator's last set target.
"""

# Standard library imports
from typing import cast

# Pose imports
from .._utils.array_chase import AngleChase, PointChase, Chase
from .._utils.array_class import array_class
from .base_interpolator import FeatureInterpolatorBase, InterpolatorSettingsBase
from modules.settings import Field


class ChaseInterpolatorSettings(InterpolatorSettingsBase):
    """Configuration for pose chase interpolation."""
    responsiveness: Field[float] = Field(0.2)
    friction:       Field[float] = Field(0.03)


class ChaseInterpolator(FeatureInterpolatorBase[ChaseInterpolatorSettings]):
    """Pose feature chase interpolator."""

    def _create_interpolator(self):
        """Create the underlying chase interpolator instance."""
        interpolator_cls = array_class(self._feature_type, Chase, AngleChase, PointChase)
        vector_size = self._feature_type.length()
        clamp_range = self._feature_type.range()
        return interpolator_cls(
            vector_size=vector_size,
            input_frequency=self.settings.input_frequency,
            responsiveness=self.settings.responsiveness,
            friction=self.settings.friction,
            clamp_range=clamp_range
        )


    def _on_settings_changed(self, _=None) -> None:
        """Handle configuration changes by updating interpolator parameters."""
        super()._on_settings_changed()
        with self._lock:
            cast(Chase, self._interpolator).input_frequency = self.settings.input_frequency
            cast(Chase, self._interpolator).responsiveness = self.settings.responsiveness
            cast(Chase, self._interpolator).friction = self.settings.friction
