"""Pose smoothing filters using Moving Average with configurable window types.

Provides predictable smoothing with bounded history window and multiple
weighting options: uniform, triangular, gaussian, exponential.
"""

# Third-party imports
import numpy as np

# Pose imports
from .._utils.array_moving_average import MovingAverage, WindowType
from ...features import BaseFeature
from ..nodes import FilterNode
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field


class MovingAverageSmootherSettings(BaseSettings):
    """Configuration for moving average smoothing."""
    window_size: Field[int]        = Field(30, description="Frames the average spans")
    window_type: Field[WindowType] = Field(WindowType.TRIANGULAR, description="How the frames in the window are weighted")


class MovingAverageSmoother(FilterNode):
    """Pose feature smoother using weighted moving average."""

    def __init__(self, settings: MovingAverageSmootherSettings, feature_type: type[BaseFeature]) -> None:
        self.settings: MovingAverageSmootherSettings = settings
        self._feature_type: type[BaseFeature] = feature_type
        self._smoother = MovingAverage(
            vector_size=feature_type.length(),
            window_size=settings.window_size,
            window_type=settings.window_type,
            clamp_range=feature_type.range()
        )

    def process(self, pose: Frame) -> Frame:
        feature_data = pose[self._feature_type]
        self._smoother.window_size = self.settings.window_size        # a new size starts the window again
        self._smoother.window_type = self.settings.window_type
        self._smoother.update(feature_data.values)
        smoothed_values: np.ndarray = self._smoother.value
        smoothed_data = type(feature_data)(values=smoothed_values, scores=feature_data.scores)
        return replace(pose, {self._feature_type: smoothed_data})

    def reset(self) -> None:
        self._smoother.reset()
