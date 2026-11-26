# Standard library imports
import math
from functools import lru_cache
from typing import Callable

# Third-party imports
import numpy as np

# Local application imports
from modules.camera import FrameWindow, degrees_per_pixel, delivered_height, frame_coverage, \
    frame_window, mode_size, warp_reprojection
from .projection import camera_bearing, focus_distance
from .rig import Rig
from .settings import RigSettings, PanoramicTrackerSettings

# The reference player's overhead reach (m), 1.8 m tall with the arms up: the height the `hands_*`
# read-outs are quoted at.
HANDS_HEIGHT: float = 2.2


@lru_cache(maxsize=8)
def _coverage(src: tuple[int, int], rows: int, fov: float, view_tilt: float, lens_fov: float,
              lens_center: tuple[float, float]) -> np.ndarray:
    """`frame_coverage` for one frame configuration, computed once per process; read-only, shared by
    every caller."""
    coverage: np.ndarray = frame_coverage(
        warp_reprojection(src, (src[0], rows), src[0], fov, view_tilt, lens_fov, lens_center), src)
    coverage.flags.writeable = False
    return coverage


def reach_radius(height: float, center_bearing: float, camera_height: float, camera_radius: float,
                 limit: Callable[[float], float], far: float = 50.0) -> float:
    """The nearest radius (m) from the fixture, along the line `center_bearing` off a camera's
    axis, at which a point `height` m above the floor is still inside that camera's picture.

    `limit(camera_bearing)` is the picture's edge at that camera column, in degrees from eye level
    (its top for a point above the lens, its bottom for one below), NaN where the column has no
    picture. Found by bisection over `[camera_radius, far]`; `inf` if not in frame even at `far`.
    """
    rise: float = height - camera_height

    def in_frame(radius: float) -> bool:
        distance: float = focus_distance(center_bearing, camera_radius, radius)
        if distance <= 1e-9:
            return False
        angle: float = math.degrees(math.atan(rise / distance))
        edge: float = limit(camera_bearing(center_bearing, camera_radius, distance))
        return angle <= edge if rise >= 0.0 else angle >= edge     # NaN edge: both False

    lo: float = max(0.0, camera_radius)
    hi: float = max(lo, far)
    if not in_frame(hi):
        return math.inf
    for _ in range(60):
        mid: float = (lo + hi) / 2.0
        if in_frame(mid):
            hi = mid
        else:
            lo = mid
    return hi


class RigSync:
    """Keeps the `Rig` in step with `RigSettings` and publishes the read-only fields the tracker
    derives: the frame once, from init fields, in the constructor; the live fields, all of them, at
    each `apply()`, on the tracker's thread."""

    def __init__(self, settings: PanoramicTrackerSettings, rig: Rig) -> None:
        self.settings: PanoramicTrackerSettings = settings
        self._rig: Rig = rig
        # Where the sensor's picture ends, per camera bearing: (top, bottom) in degrees from eye level
        self._picture_edges: tuple[Callable[[float], float], Callable[[float], float]]
        self._set_frame()
        self.apply()

    def apply(self) -> None:
        """Push the live rig settings into the `Rig` and republish what they move."""
        c: PanoramicTrackerSettings = self.settings
        r: RigSettings = c.rig
        self._rig.set_camera_radius(r.camera_radius)
        self._rig.set_camera_height(r.camera_height)
        self._rig.set_foot_offset(c.foot_offset)
        self._rig.set_zone(r.zone_min_radius, r.zone_max_radius)
        r.parallax_radius = self._rig.parallax_radius
        r.overlap = self._rig.overlap_azimuth
        self._publish_reach()

    def _set_frame(self) -> None:
        """The delivered frame's geometry from the functions the camera's warp is built with, `fov`
        for the columns and `frame_window` for the rows, published as its two edge angles. Mono and
        landscape."""
        c: PanoramicTrackerSettings = self.settings
        fov: float = c.fov
        self._rig.set_fov(fov)
        lens_center: tuple[float, float] = (c.lens_center_x, c.lens_center_y)
        src: tuple[int, int] = mode_size(False, c.resolution)
        rows: int = delivered_height(False, c.resolution, fov, c.view_tilt, c.lens_fov, lens_center)
        window = frame_window(src, (src[0], rows), src[0], fov, c.view_tilt, c.lens_fov, lens_center)
        self._rig.set_window(window, rows)
        p: RigSettings = c.rig
        p.hfov = fov
        p.vfov = window.elevation_top - window.elevation_bottom
        p.view_tilt = c.view_tilt
        p.angle_bottom = window.elevation_bottom
        p.angle_top = window.elevation_top
        self._set_picture_edges(_coverage(src, rows, fov, c.view_tilt, c.lens_fov, lens_center),
                                window, src[0], fov)

    def _set_picture_edges(self, coverage: np.ndarray, window: FrameWindow, width: int,
                           fov: float) -> None:
        """Per camera bearing, the angle where the sensor's picture ends, its top and its bottom; NaN
        outside the field or on a column with no picture."""
        dpp: float = degrees_per_pixel(fov, width)
        center: float = (width - 1) / 2.0

        def edge(bearing: float, which: int) -> float:
            if dpp <= 0.0:
                return math.nan
            x: float = center + bearing / dpp
            if x < -0.5 or x > width - 0.5:
                return math.nan
            row: int = int(coverage[int(round(min(max(x, 0.0), width - 1.0))), which])
            return window.elevation(row) if row >= 0 else math.nan

        self._picture_edges = (lambda bearing: edge(bearing, 0), lambda bearing: edge(bearing, 1))

    def _publish_reach(self) -> None:
        """How near the fixture a player can stand and be in frame: the feet on the camera axis, the
        raised hands on the axis and on the worse side of the seam."""
        top, bottom = self._picture_edges
        r: RigSettings = self.settings.rig
        camera_radius: float = max(0.0, r.camera_radius)
        seam: float = self._rig.target_fov / 2.0
        r.feet_from = reach_radius(0.0, 0.0, r.camera_height, camera_radius, bottom)
        r.hands_from = reach_radius(HANDS_HEIGHT, 0.0, r.camera_height, camera_radius, top)
        r.hands_seam = max(reach_radius(HANDS_HEIGHT, side, r.camera_height, camera_radius, top)
                           for side in (-seam, seam))
