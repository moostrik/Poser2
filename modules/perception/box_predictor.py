"""BoxPredictor: each player's box at an image's capture time, for a camera whose boxes are older than its images
(PERCEPTION.md, *The perception stage*).

A box is the tracker's latest, or, `enabled`, predicted to the capture time by a Kalman filter on the tracker's boxes,
each at its own capture time (`utils.BoxKalmanFilter`, its noise counted in the box's size). A player whose last
detection is past `max_age` has no box, so it is not cut. It runs on the perception stage's thread."""

import numpy as np

from modules.camera import TrackerAnnotation, Tracklet
from modules.settings import BaseSettings, Field, Widget
from modules.utils import BoxKalmanFilter, Rect

NIS_PUBLISH: float = 1.0    # s between writes of the nis readout, and the time it is the mean over


class BoxPredictorSettings(BaseSettings):
    """The players' boxes: how long after its last detection a box is still cut, and its prediction."""
    # Why the age is judged here: PERCEPTION.md, *The perception stage*.
    max_age: Field[float] = Field(2.0, min=0.1, max=5.0, step=0.05,
                                  description="Seconds after the last detection a player's box is still cropped")
    enabled: Field[bool]  = Field(False, description="Predict each player's box to its image's capture time")
    jitter:  Field[float] = Field(0.005, min=0.0001, max=0.1, widget=Widget.log_slider,
                                  description="Jitter of a still player's box (fraction of the box)")
    level:   Field[float] = Field(2.0, min=0.01, max=100.0, widget=Widget.log_slider,
                                  description="Acceleration the box filter expects (box sizes per second squared)")
    nis:     Field[float] = Field(0.0, access=Field.DISPLAY, description="Mean normalized innovation squared of the boxes over the last second; 1.0 on a still player when jitter is set right")


class BoxPredictor:
    """The players' boxes; see the module docstring."""

    def __init__(self, settings: BoxPredictorSettings) -> None:
        self.settings: BoxPredictorSettings = settings
        # per player: the filter and the birth of the tracklet it follows
        self._filters: dict[int, tuple[float, BoxKalmanFilter]] = {}
        # The nis readout: a running sum over the boxes since the last write
        self._nis_sum: float = 0.0
        self._nis_count: int = 0
        self._nis_published: float | None = None

    def keep(self, track_ids: set[int]) -> None:
        """Forget the players not in `track_ids`."""
        for track_id in [k for k in self._filters if k not in track_ids]:
            del self._filters[track_id]

    def box(self, track_id: int, tracklet: Tracklet[TrackerAnnotation | None], timestamp: float) -> Rect | None:
        """The player's box at `timestamp`; None once its last detection is past `max_age`. Checked on every image,
        not when the tracker last published: a latched box goes stale between tracker ticks."""
        if tracklet.is_expired(timestamp, self.settings.max_age):
            return None
        roi: Rect = tracklet.roi
        settings: BoxPredictorSettings = self.settings
        if not settings.enabled:
            self._filters.pop(track_id, None)
            return roi
        measured = np.array([roi.x, roi.y, roi.x + roi.width, roi.y + roi.height])
        followed: tuple[float, BoxKalmanFilter] | None = self._filters.get(track_id)
        if followed is None or followed[0] != tracklet.created_at:      # a new player on this slot
            followed = (tracklet.created_at, BoxKalmanFilter(measured, tracklet.last_active, settings.jitter, settings.level))
            self._filters[track_id] = followed
        elif tracklet.last_active > followed[1].time:                   # a new detection
            followed[1].jitter = settings.jitter
            followed[1].level = settings.level
            followed[1].update(measured, tracklet.last_active)
            self._record_nis(followed[1].nis, timestamp)
        x0, y0, x1, y1 = (float(v) for v in followed[1].predict(timestamp))
        return Rect(x0, y0, x1 - x0, y1 - y0)

    def _record_nis(self, nis: float, timestamp: float) -> None:
        """Add a box's NIS to the running mean and write the mean to the settings when a second has passed."""
        self._nis_sum += nis
        self._nis_count += 1
        if self._nis_published is None:
            self._nis_published = timestamp
        elif timestamp - self._nis_published >= NIS_PUBLISH:
            self.settings.nis = self._nis_sum / self._nis_count
            self._nis_sum, self._nis_count, self._nis_published = 0.0, 0, timestamp
