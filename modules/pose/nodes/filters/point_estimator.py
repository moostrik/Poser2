"""The point estimator: a constant-velocity Kalman filter on a pose's points."""

import numpy as np

from .._utils.array_kalman import Kalman
from ...features import Points2D
from ..nodes import FilterNode
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field, Widget

START_SPEED_TIME: float = 0.5       # s; a new point's speed is unknown up to the motion level times this


class PointEstimatorSettings(BaseSettings):
    """Configuration for the point estimator."""
    jitter:       Field[float] = Field(0.005, min=0.0001, max=0.1,  widget=Widget.log_slider, description="Jitter of a still player's points (fraction of the box)")
    rest_level:   Field[float] = Field(0.1,   min=0.001,  max=10.0, widget=Widget.log_slider, description="Acceleration the filter expects at rest (box sizes per second squared)")
    motion_level: Field[float] = Field(5.0,   min=0.1,    max=100.0, widget=Widget.log_slider, description="Acceleration the filter expects in motion (box sizes per second squared)")
    reset_gap:    Field[float] = Field(0.25,  min=0.0,    max=2.0,  step=0.01,                description="Time without a point after which it starts again (s)")


class PointEstimator(FilterNode):
    """Estimates each point's position and velocity from the frames' points: an update on a valid point, a
    prediction only on a missing one, a fresh start after ``reset_gap`` without one. A point missing on a
    frame is NaN with score 0.0 on that frame; its state lives on inside the filter."""

    def __init__(self, settings: PointEstimatorSettings) -> None:
        self.settings: PointEstimatorSettings = settings
        self._num_points: int = Points2D.length()
        self._filter: Kalman = Kalman(self._num_points * 2, settings.reset_gap)
        self._timestamp: float | None = None

    def process(self, pose: Frame) -> Frame:
        points = pose[Points2D]
        measured = points.valid_mask & (points.scores > 0.0)
        z = np.where(measured[:, np.newaxis], points.values, np.nan).reshape(-1).astype(float)

        dt: float = 0.0 if self._timestamp is None else pose.timestamp - self._timestamp
        self._timestamp = pose.timestamp
        settings = self.settings
        self._filter.reset_gap = settings.reset_gap
        self._filter.predict(dt, settings.rest_level)
        self._filter.update(z, settings.jitter ** 2, (settings.motion_level * START_SPEED_TIME) ** 2)

        low, high = Points2D.range()
        position = np.clip(self._filter.position.reshape(self._num_points, 2), low, high)
        values = np.where(measured[:, np.newaxis], position, np.nan).astype(np.float32)
        scores = np.where(measured, points.scores, 0.0).astype(np.float32)
        return replace(pose, {Points2D: Points2D(values, scores)})

    def reset(self) -> None:
        self._filter.reset()
        self._timestamp = None
