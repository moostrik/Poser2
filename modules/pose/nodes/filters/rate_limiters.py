"""Pose smoothing filters using rate limiting for controlled motion."""

import numpy as np

from ...features import BaseFeature
from .._utils.array_class import array_class
from .._utils.array_rate_limit import RateLimit, AngleRateLimit, PointRateLimit, ArrayRateLimit
from ..nodes import FilterNode
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field


class RateLimiterSettings(BaseSettings):
    """Configuration for pose rate limiting: the fastest a value may move, per second."""
    max_increase: Field[float] = Field(1.0, min=0.0, description="Fastest rise (units per second)")
    max_decrease: Field[float] = Field(1.0, min=0.0, description="Fastest fall (units per second)")


class RateLimiter(FilterNode):
    """Pose feature smoother using asymmetric rate limiting."""

    def __init__(self, settings:RateLimiterSettings, feature_type: type[BaseFeature]) -> None:
        self.settings: RateLimiterSettings = settings
        self._feature_type: type[BaseFeature] = feature_type
        limiter_cls = array_class(feature_type, RateLimit, AngleRateLimit, PointRateLimit)
        self._limiter: ArrayRateLimit = limiter_cls(
            vector_size=feature_type.length(),
            max_increase=settings.max_increase,
            max_decrease=settings.max_decrease,
            clamp_range= feature_type.range()
        )
        self.settings.bind_all(self._on_settings_changed)

    def __del__(self):
        try:
            self.settings.unbind_all(self._on_settings_changed)
        except (AttributeError, ValueError):
            pass

    def _on_settings_changed(self, _=None) -> None:
        self._limiter.max_increase = self.settings.max_increase
        self._limiter.max_decrease = self.settings.max_decrease

    def process(self, pose: Frame) -> Frame:
        feature_data = pose[self._feature_type]
        self._limiter.update(feature_data.values, pose.timestamp)
        limited_values: np.ndarray = self._limiter.value
        limited_data = type(feature_data)(values=limited_values, scores=feature_data.scores)
        return replace(pose, {self._feature_type: limited_data})

    def reset(self) -> None:
        self._limiter.reset()
