import math

from modules.camera import FrameWindow, flip_v_roi, frame_window
from modules.utils import Rect

from .panoramic_annotation import PanoramicAnnotation
from .projection import azimuth_to_camera_x, camera_azimuth, camera_local_to_azimuth, \
    center_distance, wrap180


# Tallest `estimate_height` reading that is a measurement (m), above any real reach.
_MAX_HEIGHT: float = 3.0

# How near any frame edge (fraction of the frame) a box is clipped, its height no measurement.
_CLIP_MARGIN: float = 0.005


def height_is_measured(height: float) -> bool:
    """Whether an `estimate_height` reading is a measurement, not NaN."""
    return math.isfinite(height) and 0.0 < height


class Rig:
    """The installation as the tracker models it — the camera radius, the lens height, the tracked
    zone and the delivered frame's row model — and what a camera's box means in it: world azimuth,
    distance and height (`annotate`), and where a column falls against the field edges, the overlap
    and the zone."""

    def __init__(self, cam_fov: float, target_fov: float, flip_v: tuple[bool, ...] = ()) -> None:
        self.cam_fov: float = cam_fov
        self.target_fov: float = target_fov
        # Per cam id, whether the warp delivers that camera's frame flipped top to bottom; the row
        # model is the unflipped frame's. A cam id past the tuple is not flipped.
        self._flip_v: tuple[bool, ...] = flip_v

        # Lens distance from the fixture axis (m); 0 disables the parallax correction.
        self._camera_radius: float = 0.0
        # How far below the feet the detector's box bottom sits, in frame heights (`_foot_px`).
        self._foot_offset: float = 0.0
        # Lens height above the floor (m).
        self._camera_height: float = 0.5
        # The tracked floor, as radii from the fixture axis. `set_zone` replaces these defaults.
        self._min_radius: float = 1.5
        self._max_radius: float = 3.5
        # Derived by `_update_overlap_band` and `_update_parallax_depth`; they must exist before
        # `set_zone` derives them.
        self.overlap_band: float = self.cam_fov - self.target_fov
        self.overlap_azimuth: float = self.cam_fov - self.target_fov
        self.parallax_radius: float = (self._min_radius + self._max_radius) / 2.0
        self.set_zone(self._min_radius, self._max_radius)

        # Until `set_window`, an untilted 1280 x 800 frame with the ideal lens.
        self.set_window(frame_window((1280, 800), (1280, 800), 1280, cam_fov, 0.0), 800)

    def annotate(self, roi: Rect, cam_id: int) -> PanoramicAnnotation:
        """Everything one box of camera `cam_id` says about one player."""
        local_angle, world_angle, distance = self.calc_angle(roi, cam_id)
        radius: float = self._radius(local_angle, distance)
        return PanoramicAnnotation(local_angle, world_angle, self.angle_in_overlap(local_angle), distance,
                          self.estimate_height(self.row_roi(roi, cam_id)), radius=radius,
                          zone_distance=self.zone_distance(radius))

    def calc_angle(self, roi: Rect, cam_id: int) -> tuple[float, float, float]:
        """Local angle, world azimuth at `parallax_radius`, and distance (m) of one box."""
        local_angle: float = self._calc_local_angle(roi)
        world_angle: float = self._local_to_azimuth(local_angle, cam_id)
        return local_angle, world_angle, self.estimate_distance(self.row_roi(roi, cam_id))

    def row_roi(self, roi: Rect, cam_id: int) -> Rect:
        """Camera `cam_id`'s box in the rows of the row model: turned over when the warp delivers that
        camera's frame flipped top to bottom (`flip_v`)."""
        if cam_id < len(self._flip_v) and self._flip_v[cam_id]:
            return flip_v_roi(roi)
        return roi

    def column_to_azimuth(self, cam_id: int, x: float) -> float:
        """World azimuth (degrees, [0, 360)) of a normalised column of camera `cam_id`, through
        `calc_angle`'s chain."""
        return self._local_to_azimuth(x * self.cam_fov, cam_id)

    def _local_to_azimuth(self, local_angle: float, cam_id: int) -> float:
        return camera_local_to_azimuth(local_angle, cam_id, self.cam_fov, self.target_fov,
                                       self._camera_radius, self.parallax_radius)

    def _foot_px(self, roi: Rect) -> float:
        """The row (px) the feet are on: the box bottom less `foot_offset` frame heights."""
        return (roi.y + roi.height - self._foot_offset) * (self._rows - 1)

    def estimate_distance(self, roi: Rect) -> float:
        """Distance (m) from the camera to where the feet meet the floor,
        `camera_height * focal / (foot_px - horizon_px)`; unclamped, `inf` for feet at or above the
        horizon."""
        below: float = self._foot_px(roi) - self._horizon_px  # px below the horizon
        if below <= 0.0:
            return math.inf
        return self._camera_height * self._focal / below

    def beyond_zone(self, local_angle: float, distance: float) -> bool:
        """Whether a player at this column and camera distance stands past the zone's far edge, as a
        radius from the fixture."""
        return self._radius(local_angle, distance) > self._max_radius

    def _radius(self, local_angle: float, distance: float) -> float:
        """The radius from the fixture axis (m) of a player at this column and camera distance."""
        return center_distance(local_angle - self.cam_fov / 2.0, distance, self._camera_radius)

    def zone_distance(self, radius: float) -> float:
        """Where a radius from the fixture axis (m) falls in the zone: 0 at its near edge, 1 at its
        far edge, clamped; NaN without a reading or without a zone."""
        width: float = self._max_radius - self._min_radius
        if not math.isfinite(radius) or width <= 0.0:
            return math.nan
        return min(max((radius - self._min_radius) / width, 0.0), 1.0)

    def estimate_height(self, roi: Rect) -> float:
        """The player's height (m) from the box's top and bottom rows,
        `camera_height * (foot_px - top_px) / (foot_px - horizon_px)`; NaN for feet at or above the
        horizon, a reading past `_MAX_HEIGHT`, or a box within `_CLIP_MARGIN` of a frame edge."""
        rows: int = self._rows - 1
        foot_px: float = self._foot_px(roi)
        below: float = foot_px - self._horizon_px
        if below <= 0.0:
            return math.nan
        if (roi.y <= _CLIP_MARGIN or roi.y + roi.height >= 1.0 - _CLIP_MARGIN
                or roi.x <= _CLIP_MARGIN or roi.x + roi.width >= 1.0 - _CLIP_MARGIN):
            return math.nan
        span: float = foot_px - roi.y * rows                 # head to corrected feet, px
        height: float = self._camera_height * span / below
        return height if 0.0 < height < _MAX_HEIGHT else math.nan

    def _calc_local_angle(self, roi: Rect) -> float:
        """The bearing (degrees) of the box center within this camera's field."""
        normalized_x: float = roi.x + roi.width / 2.0
        return normalized_x * self.cam_fov

    def angle_in_overlap(self, local_angle: float) -> bool:
        """Whether this column is inside the band a neighbouring camera also sees, `overlap_band` in
        from either field edge."""
        return local_angle <= self.overlap_band or local_angle >= self.cam_fov - self.overlap_band

    def angle_in_edge(self, local_angle: float, degrees: float) -> bool:
        """Is this column within `degrees` of either end of the camera's own field?"""
        return local_angle <= degrees or local_angle >= self.cam_fov - degrees

    def angle_from_edge(self, local_angle: float) -> float:
        return min(local_angle, self.cam_fov - local_angle)

    @staticmethod
    def angle_diff(a: float, b: float) -> float:
        diff: float = abs(a - b)
        if diff > 180.0:
            diff = 360.0 - diff
        return diff

    def _update_parallax_depth(self) -> None:
        """`parallax_radius`, the one depth the world azimuth is corrected at: the zone's harmonic
        mean, `2·min·max/(min+max)`."""
        self.parallax_radius = (2.0 * self._min_radius * self._max_radius
                                / max(1e-6, self._min_radius + self._max_radius))

    def _update_overlap_band(self) -> None:
        """The overlap threshold: `overlap_band`, a local angle at the zone's far edge, clamped to
        `[0, cam_fov/2]`; and `overlap_azimuth`, the same threshold in world azimuth at
        `parallax_radius`. Both are `cam_fov - target_fov` at `camera_radius` 0."""
        bare: float = max(0.0, self.cam_fov - self.target_fov)
        if self._camera_radius <= 0.0 or self._max_radius <= 0.0:
            self.overlap_band = bare
            self.overlap_azimuth = bare
            return

        # The local threshold, at the zone's far edge.
        axis: float = camera_azimuth(0, self.target_fov)
        edge: float = camera_local_to_azimuth(self.cam_fov, 0, self.cam_fov, self.target_fov,
                                              self._camera_radius, self._max_radius)
        half_span: float = wrap180(edge - axis)
        x: float | None = azimuth_to_camera_x(axis + self.target_fov - half_span, 0, self.cam_fov,
                                              self.target_fov, self._camera_radius, self._max_radius)
        band: float = self.cam_fov - x * self.cam_fov if x is not None else 0.0
        self.overlap_band = min(max(0.0, band), self.cam_fov / 2.0)

        # The same threshold in azimuth at `parallax_radius`, from the seam this camera's far edge
        # sits on; zero when the band is zero.
        if self.overlap_band <= 0.0:
            self.overlap_azimuth = 0.0
            return
        inner: float = camera_local_to_azimuth(self.cam_fov - self.overlap_band, 0, self.cam_fov,
                                               self.target_fov, self._camera_radius,
                                               self.parallax_radius)
        self.overlap_azimuth = max(0.0, 2.0 * wrap180(self.target_fov - inner))

    # SET
    def set_fov(self, cam_fov: float) -> None:
        self.cam_fov = cam_fov
        self._update_overlap_band()

    def set_camera_radius(self, camera_radius: float) -> None:
        """How far each lens sits from the fixture axis (m). Re-derives the zone, which depends on
        it too."""
        self._camera_radius = max(0.0, camera_radius)
        self.set_zone(self._min_radius, self._max_radius)

    def set_camera_height(self, camera_height: float) -> None:
        self._camera_height = camera_height

    def set_foot_offset(self, foot_offset: float) -> None:
        """How far below the feet the detector's box bottom sits, in frame heights. See `_foot_px`."""
        self._foot_offset = max(0.0, foot_offset)

    def set_zone(self, min_radius: float, max_radius: float) -> None:
        """The tracked floor, as two radii from the fixture axis. Derives the parallax depth, the
        overlap band, and the far edge `beyond_zone` tests."""
        self._min_radius = max(0.0, min_radius)
        self._max_radius = max(self._min_radius, max_radius)
        self._update_parallax_depth()
        self._update_overlap_band()

    def set_window(self, window: FrameWindow, rows: int) -> None:
        """The delivered frame's row model: `rows` tall, horizon at `window.horizon_px`,
        `window.focal` px per unit of tangent."""
        self._window: FrameWindow = window
        self._rows: int = max(2, rows)
        self._horizon_px: float = window.horizon_px
        self._focal: float = max(1e-6, window.focal)
