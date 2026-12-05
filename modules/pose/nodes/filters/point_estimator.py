"""The point estimator: a constant-velocity Kalman filter on a pose's points, in the image."""

import numpy as np

from .._utils.array_kalman import Adaptation, PointKalman
from ...features import BBox, ImagePoints2D, ImagePointVelocity2D, Points2D
from ..nodes import FilterNode
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field, Widget

NIS_PUBLISH: float = 1.0            # s between writes of the nis readout, and the time it is the mean over


class PointEstimatorSettings(BaseSettings):
    """Configuration for the point estimator."""
    adaptation:   Field[Adaptation] = Field(Adaptation.NIS, description="What moves a point between the rest and the motion level: nothing, how far the filter misses, or misses that lean one way")
    jitter:      Field[float] = Field(0.005, min=0.0001, max=0.1,  widget=Widget.log_slider, description="Jitter of a still player's points (fraction of the box)")
    rest_level:   Field[float] = Field(0.1,   min=0.001,  max=10.0, widget=Widget.log_slider, description="Acceleration the filter expects at rest (box sizes per second squared)")
    motion_level: Field[float] = Field(5.0,   min=0.1,    max=100.0, widget=Widget.log_slider, description="Acceleration the filter expects in motion (box sizes per second squared)")
    max_deviation: Field[float] = Field(0.05, min=0.001,  max=0.5,  widget=Widget.log_slider, description="Uncertainty of a point's position at which it is lost (fraction of the box)")
    nis:         Field[float] = Field(0.0,   access=Field.DISPLAY, description="Mean normalized innovation squared over the last second; 1.0 on a still player when jitter is set right")


class PointEstimator(FilterNode):
    """Estimates each point's position and velocity in the image from the frames' points and box: an update on
    a valid point, a prediction only on a missing one. Each point's expected acceleration moves between the
    rest level and the motion level by the ``adaptation``.

    A point's score is its presence, the detector's confidence low-passed, times its certainty, which falls
    from 1.0 to 0.0 as its position's standard deviation grows to ``max_deviation``. At 0.0 the point is lost
    and starts again at its next measurement.

    The pose leaves with the state in the image as ``ImagePoints2D`` and ``ImagePointVelocity2D``, a point not
    measured on this pose predicted, with its score, until it is lost; and with ``Points2D`` as the estimated
    positions set back in the frame's own box, NaN with score 0.0 for a point not measured on this pose. A pose
    without a valid box measures no point."""

    def __init__(self, settings: PointEstimatorSettings) -> None:
        self.settings: PointEstimatorSettings = settings
        self._filter: PointKalman = PointKalman(Points2D.length())
        # The nis readout: a running sum over the frames since the last write
        self._nis_sum: float = 0.0
        self._nis_count: int = 0
        self._nis_published: float | None = None

    def process(self, pose: Frame) -> Frame:
        points = pose[Points2D]
        rect = pose[BBox].to_rect_or_none()
        size = np.full(2, np.nan)
        image = np.full(points.values.shape, np.nan)
        if rect is not None:
            size = np.array([rect.width, rect.height], dtype=float)
            image = points.to_image(rect).values.astype(float)
        measured = (rect is not None) & points.valid_mask & (points.scores > 0.0)

        settings = self.settings
        estimator = self._filter
        estimator.adaptation = Adaptation(int(settings.adaptation))
        estimator.jitter = settings.jitter
        estimator.rest_level = settings.rest_level
        estimator.motion_level = settings.motion_level
        estimator.max_deviation = settings.max_deviation
        estimator.update(image, points.scores, size, pose.timestamp)
        self._record_nis(estimator.innovation_nis, pose.timestamp)

        low, high = ImagePoints2D.range()
        position = np.clip(estimator.position, low, high).astype(np.float32)
        velocity = estimator.velocity.astype(np.float32)
        has_state = np.all(np.isfinite(position), axis=1)
        scores = np.where(has_state, estimator.score, 0.0).astype(np.float32)
        in_image = ImagePoints2D(position, scores)

        in_box = Points2D.create_dummy()
        if rect is not None:
            estimated = in_image.to_box(rect)
            measured &= has_state
            in_box = Points2D(np.where(measured[:, np.newaxis], estimated.values, np.nan).astype(np.float32),
                              np.where(measured, scores, 0.0).astype(np.float32))
        return replace(pose, {
            Points2D:             in_box,
            ImagePoints2D:        in_image,
            ImagePointVelocity2D: ImagePointVelocity2D(velocity, scores.copy()),
        })

    def _record_nis(self, nis: float, timestamp: float) -> None:
        """Add a frame's NIS to the running mean and write the mean to the settings when a second has passed."""
        if not np.isnan(nis):
            self._nis_sum += nis
            self._nis_count += 1
        if self._nis_published is None:
            self._nis_published = timestamp
        elif timestamp - self._nis_published >= NIS_PUBLISH and self._nis_count > 0:
            self.settings.nis = self._nis_sum / self._nis_count
            self._nis_sum, self._nis_count, self._nis_published = 0.0, 0, timestamp

    def reset(self) -> None:
        self._filter.reset()
        self._nis_sum, self._nis_count, self._nis_published = 0.0, 0, None
