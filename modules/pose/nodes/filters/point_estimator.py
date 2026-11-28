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
    reset_gap:    Field[float] = Field(0.25,  min=0.0,    max=2.0,  step=0.01,                description="Time without a point after which it starts again (s)")
    nis:          Field[float] = Field(0.0,   access=Field.READ, description="Mean normalized innovation squared over the last second; 1.0 on a still player when jitter is set right")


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
        estimator.reset_gap = settings.reset_gap
        estimator.update(image, points.scores, size, pose.timestamp)
        self._record_nis(estimator.innovation_nis, pose.timestamp)

        shown = measured[:, np.newaxis]
        scores = np.where(measured, points.scores, 0.0).astype(np.float32)
        low, high = ImagePoints2D.range()
        position = np.clip(np.where(shown, estimator.position, np.nan), low, high).astype(np.float32)
        velocity = np.where(shown, estimator.velocity, np.nan).astype(np.float32)
        in_image = ImagePoints2D(position, scores)
        return replace(pose, {
            Points2D:             in_image.to_box(rect) if rect is not None else Points2D.create_dummy(),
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
