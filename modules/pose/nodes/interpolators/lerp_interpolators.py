"""Pose linear interpolation filters for predictable motion interpolation.

Provides true linear interpolation for angles, points, and deltas over exactly
one input interval. Creates predictable, constant-rate movement that completes
when the next target arrives.

Thread Safety:
--------------
Designed for multi-threaded operation:
- Input thread: Calls submit() at ~30 FPS
- Main thread: Calls update() at 60+ FPS

VectorLerp classes are NOT thread-safe. LerpInterpolator
serializes all access using a lock to prevent concurrent set_target() and update() calls.
"""
# Pose imports
from ...features import BaseFeature
from .._utils.array_class import array_class
from .._utils.array_lerp import AngleLerp, PointLerp, Lerp
from .base_interpolator import FeatureInterpolatorBase, InterpolatorSettingsBase
from typing import cast


class LerpInterpolatorSettings(InterpolatorSettingsBase):
    """Configuration for pose linear interpolation."""
    pass


class LerpInterpolator(FeatureInterpolatorBase[LerpInterpolatorSettings]):
    """Pose feature linear interpolator."""

    def __init__(self, settings:LerpInterpolatorSettings, feature_type: type[BaseFeature]):
        super().__init__(settings,feature_type)

    def _create_interpolator(self):
        """Create the underlying lerp interpolator instance."""
        interp_class = array_class(self._feature_type, Lerp, AngleLerp, PointLerp)
        vector_size = self._feature_type.length()
        clamp_range = self._feature_type.range()
        return interp_class(
            vector_size=vector_size,
            input_frequency=self.settings.input_frequency,
            clamp_range=clamp_range
        )

    def _on_settings_changed(self, _=None) -> None:
        """Handle configuration changes by updating interpolator parameters."""
        super()._on_settings_changed()
        with self._lock:
            # Cast to VectorLerp to access input_frequency property
            cast(Lerp, self._interpolator).input_frequency = self.settings.input_frequency
