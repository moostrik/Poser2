"""Pose smoothing filters using EMA (Exponential Moving Average) with attack/release.

Provides asymmetric smoothing for angles, points, and deltas with different
response rates for increasing vs decreasing values.
"""

# Third-party imports
import numpy as np

# Pose imports
from .._utils.array_class import array_class
from .._utils.array_ema_smooth import EmaSmooth, AngleEmaSmooth, PointEmaSmooth
from ...features import BaseFeature
from ..nodes import FilterNode
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field


class EmaSmootherSettings(BaseSettings):
    """Configuration for EMA smoothing with automatic change notification."""
    attack:  Field[float] = Field(0.95)
    release: Field[float] = Field(0.8)


class EmaSmoother(FilterNode):
    """Pose feature smoother using EMA with attack/release."""

    def __init__(self, settings: EmaSmootherSettings, feature_type: type[BaseFeature]) -> None:
        self.settings: EmaSmootherSettings = settings
        self._feature_type: type[BaseFeature] = feature_type
        smoother_cls = array_class(feature_type, EmaSmooth, AngleEmaSmooth, PointEmaSmooth)
        self._smoother = smoother_cls(
            vector_size=feature_type.length(),
            attack=settings.attack,
            release=settings.release,
            clamp_range=feature_type.range()
        )
        self.settings.bind_all(self._on_settings_changed)

    def __del__(self):
        """Cleanup settings listener to prevent memory leaks."""
        try:
            self.settings.unbind_all(self._on_settings_changed)
        except (AttributeError, ValueError):
            pass  # Settings already cleaned up or listener not found

    def _on_settings_changed(self, _=None) -> None:
        self._smoother.attack = self.settings.attack
        self._smoother.release = self.settings.release

    def process(self, pose: Frame) -> Frame:
        feature_data = pose[self._feature_type]
        self._smoother.update(feature_data.values, pose.timestamp)
        smoothed_values: np.ndarray = self._smoother.value
        smoothed_data = type(feature_data)(values=smoothed_values, scores=feature_data.scores)
        return replace(pose, {self._feature_type: smoothed_data})

    def reset(self) -> None:
        self._smoother.reset()
