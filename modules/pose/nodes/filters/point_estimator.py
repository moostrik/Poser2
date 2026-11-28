"""The point estimator: a constant-velocity Kalman filter on a pose's points, in the image."""

import numpy as np

from .._utils.array_kalman import Adaptation, PointKalman
from ...features import BBox, ImagePoints2D, ImagePointVelocity2D, Points2D
from ..nodes import FilterNode
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field, Widget


class PointEstimatorSettings(BaseSettings):
    """Configuration for the point estimator."""
    adaptation:   Field[Adaptation] = Field(Adaptation.NIS, description="What moves a point between the rest and the motion level: nothing, how far the filter misses, or misses that lean one way")
    jitter:      Field[float] = Field(0.005, min=0.0001, max=0.1,  widget=Widget.log_slider, description="Jitter of a still player's points (fraction of the box)")
    rest_level:   Field[float] = Field(0.1,   min=0.001,  max=10.0, widget=Widget.log_slider, description="Acceleration the filter expects at rest (box sizes per second squared)")
    motion_level: Field[float] = Field(5.0,   min=0.1,    max=100.0, widget=Widget.log_slider, description="Acceleration the filter expects in motion (box sizes per second squared)")
    reset_gap:    Field[float] = Field(0.25,  min=0.0,    max=2.0,  step=0.01,                description="Time without a point after which it starts again (s)")


class PointEstimator(FilterNode):
    """Estimates each point's position and velocity in the image from the frames' points and box: an update on
    a valid point, a prediction only on a missing one, a fresh start after ``reset_gap`` without one. Each
    point's expected acceleration moves between the rest level and the motion level by the ``adaptation``.

    The pose leaves with ``Points2D`` as the estimated positions set back in the frame's own box, and with the
    state in the image as ``ImagePoints2D`` and ``ImagePointVelocity2D``. A point missing on a frame is NaN with
    score 0.0 in all three; its state lives on inside the filter. A pose without a valid box has every point
    missing."""

    def __init__(self, settings: PointEstimatorSettings) -> None:
        self.settings: PointEstimatorSettings = settings
        self._filter: PointKalman = PointKalman(Points2D.length())

    def process(self, pose: Frame) -> Frame:
        points = pose[Points2D]
        box = pose[BBox]
        origin = np.full(2, np.nan)
        size = np.full(2, np.nan)
        image = np.full(points.values.shape, np.nan)
        if box.valid_count == len(box):
            rect = box.to_rect()
            if rect.width > 0.0 and rect.height > 0.0:
                origin = np.array([rect.x, rect.y], dtype=float)
                size = np.array([rect.width, rect.height], dtype=float)
                image = points.to_image(rect).values.astype(float)
        measured = bool(np.all(np.isfinite(size))) & points.valid_mask & (points.scores > 0.0)

        settings = self.settings
        estimator = self._filter
        estimator.adaptation = Adaptation(int(settings.adaptation))
        estimator.jitter = settings.jitter
        estimator.rest_level = settings.rest_level
        estimator.motion_level = settings.motion_level
        estimator.reset_gap = settings.reset_gap
        estimator.update(image, points.scores, size, pose.timestamp)

        shown = measured[:, np.newaxis]
        scores = np.where(measured, points.scores, 0.0).astype(np.float32)
        with np.errstate(invalid='ignore'):
            position = np.where(shown, estimator.position, np.nan)
            velocity = np.where(shown, estimator.velocity, np.nan)
            in_box = (position - origin) / size
        return replace(pose, {
            Points2D:             Points2D(_clipped(in_box, Points2D), scores),
            ImagePoints2D:        ImagePoints2D(_clipped(position, ImagePoints2D), scores.copy()),
            ImagePointVelocity2D: ImagePointVelocity2D(velocity.astype(np.float32), scores.copy()),
        })

    def reset(self) -> None:
        self._filter.reset()


def _clipped(values: np.ndarray, feature_type: type[Points2D] | type[ImagePoints2D]) -> np.ndarray:
    """``values`` within the feature's range, as the feature stores them."""
    low, high = feature_type.range()
    return np.clip(values, low, high).astype(np.float32)
