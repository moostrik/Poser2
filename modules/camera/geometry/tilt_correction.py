"""The tilt correction: the reprojection that shows a tilted camera's flat frame as a level camera's, and boxes and
keypoints through it."""

import math

import numpy as np

from modules.utils import Rect

from ..settings import Projection
from .frame_window import FrameWindow, centered_window
from .orientation import correction_roll, wrapped_angle
from .reprojection import CylindricalReprojection, FlatLens, PerspectiveReprojection, Reprojection, \
    rotation_reprojection, rotated_size, turns

TILT_STEP: float = 0.25             # ° the tilt moves before the frames are straightened anew
EDGE_POINTS: int = 9                # points per edge a box is moved by: its edges bend under a map that is no homography


def straight_uv(reprojection: Reprojection, points: np.ndarray) -> np.ndarray:
    """uv points (N, 2) of the source frame to uv of the straight image."""
    source: np.ndarray = np.array(reprojection.source_size, dtype=np.float64)
    size: np.ndarray = np.array(reprojection.size, dtype=np.float64)
    return reprojection.straight_points(np.asarray(points, dtype=np.float64) * source) / size


def moved_a_step(tilt: float, roll: float, last_tilt: float, last_roll: float) -> bool:
    """The tilt or the roll (°) moved `TILT_STEP` from the last a reprojection was made for."""
    return abs(tilt - last_tilt) >= TILT_STEP or abs(wrapped_angle(roll - last_roll)) >= TILT_STEP


def corrected_roi(roi: Rect, reprojection: Reprojection) -> Rect:
    """A normalized box straightened with the frame: the box round its moved edge points, in the frame."""
    x0, y0, x1, y1 = roi.x, roi.y, roi.x + roi.width, roi.y + roi.height
    along: np.ndarray = np.linspace(0.0, 1.0, EDGE_POINTS)
    xs, ys = x0 + along * (x1 - x0), y0 + along * (y1 - y0)
    edges: np.ndarray = np.concatenate([np.column_stack([xs, np.full(EDGE_POINTS, y0)]),
                                        np.column_stack([xs, np.full(EDGE_POINTS, y1)]),
                                        np.column_stack([np.full(EDGE_POINTS, x0), ys]),
                                        np.column_stack([np.full(EDGE_POINTS, x1), ys])])
    moved: np.ndarray = straight_uv(reprojection, edges)
    left, top = np.clip(moved.min(axis=0), 0.0, 1.0)
    right, bottom = np.clip(moved.max(axis=0), 0.0, 1.0)
    return Rect(float(left), float(top), float(right - left), float(bottom - top))


def corrected_keypoints(keypoints: np.ndarray | None, reprojection: Reprojection) -> np.ndarray | None:
    """Keypoints (N, 3) straightened with the frame; the scores stay."""
    if keypoints is None:
        return None
    corrected: np.ndarray = keypoints.copy()
    corrected[:, :2] = straight_uv(reprojection, keypoints[:, :2])
    return corrected


class TiltCorrection:
    """The current reprojection of a camera's frames from its flat lens through its `rotation` (°), in its `projection`:
    perspective fitted to the frame (`PerspectiveReprojection.fitted`) or cylindrical (`cylindrical_view`), looking at
    `view_tilt` (°); with `enabled` off, the rotation alone. A new one only for a real change, so a consumer rebuilds what
    it derives only then. `tilt` and `roll` are the reading it was made for, the roll less the rotation
    (`correction_roll`); NaN for the rotation alone."""

    def __init__(self, enabled: bool, view_tilt: float = 0.0, rotation: float = 0.0,
                 projection: Projection = Projection.PERSPECTIVE) -> None:
        self.enabled: bool = enabled
        self.view_tilt: float = view_tilt
        self.rotation: float = rotation
        self.projection: Projection = projection
        self.reprojection: Reprojection | None = None
        self.tilt: float = math.nan
        self.roll: float = math.nan
        self._angle: float = math.nan       # the tilt past `view_tilt`, which `reprojection` turns by
        self._size: tuple[int, int] | None = None
        self._intrinsics: list[list[float]] | None = None

    def update(self, tilt: float, roll: float, intrinsics: list[list[float]] | None, size: tuple[int, int]) -> None:
        """`tilt` and `roll` are the IMU's, the roll holding the rotation, NaN without a reading; with no tilt, no lens
        or the correction off, the frames are turned by the rotation alone, about their lens or without one as pixels
        (`rotation_reprojection`), and pass as they are at rotation 0. A new reprojection when the tilt or the roll moves
        `TILT_STEP`, and for another lens or size."""
        changed: bool = self._size != size or self._intrinsics != intrinsics
        # The frame's rows run opposite to the lens's and the IMU's: in the frame's rows a tilt is the opposite tilt
        # on the lens with its center row flipped, and a turn the opposite turn.
        if not self.enabled or intrinsics is None or math.isnan(tilt):
            if changed or not math.isnan(self.tilt):
                self.tilt = self.roll = math.nan
                self._size, self._intrinsics = size, intrinsics
                if intrinsics is None:
                    self.reprojection = rotation_reprojection(size, -self.rotation)
                elif turns(self.rotation):
                    self.reprojection = PerspectiveReprojection.fitted(_lens_in_rows(intrinsics, size), size, rotation=-self.rotation)
                else:
                    self.reprojection = None
            return
        angle: float = tilt - self.view_tilt
        turn: float = correction_roll(roll, self.rotation)
        if changed or math.isnan(self.tilt) or moved_a_step(angle, turn, self._angle, self.roll):
            self.tilt = tilt
            self.roll = turn
            self._angle = angle
            self._size, self._intrinsics = size, intrinsics
            lens: FlatLens = _lens_in_rows(intrinsics, size)
            if self.projection == Projection.CYLINDRICAL:
                self.reprojection = cylindrical_view(lens, size, rotation=-self.rotation, tilt=-angle, roll=-turn)
            else:
                self.reprojection = PerspectiveReprojection.fitted(lens, size, rotation=-self.rotation, tilt=-angle, roll=-turn)


def _lens_in_rows(intrinsics: list[list[float]], size: tuple[int, int]) -> FlatLens:
    """The lens of `intrinsics` in the frame's rows: normalized, its center row flipped."""
    lens: np.ndarray = np.array(intrinsics, dtype=np.float64)
    lens /= lens[2, 2]
    lens[1, 2] = size[1] - lens[1, 2]
    return FlatLens(lens)


def straight_intrinsics(intrinsics: list[list[float]] | None, reprojection: Reprojection | None, mirror: bool,
                        size: tuple[int, int]) -> list[list[float]] | None:
    """The lens (3x3, px) of a frame of `size` and `intrinsics` straightened by `reprojection`, then mirrored: the
    view's where it is straightened, its center row as the frame's lens counts it. None without a lens."""
    if intrinsics is None or (reprojection is not None and not reprojection.has_lens):
        return None
    lens: np.ndarray = np.array(intrinsics, dtype=np.float64)
    width: int = size[0]
    if isinstance(reprojection, PerspectiveReprojection):
        width, height = reprojection.size
        lens = _lens_in_rows(reprojection.intrinsics.tolist(), (width, height)).intrinsics
    if mirror:
        lens[0, 2] = width - lens[0, 2]
    return lens.tolist()


def cylindrical_view(lens: FlatLens, size: tuple[int, int], rotation: float = 0.0, tilt: float = 0.0,
                     roll: float = 0.0) -> CylindricalReprojection:
    """A flat frame of `size` shown as a panorama at its lens's focal, its center row the elevation the camera looks
    at; the straight image is `size`, its sides swapped for a quarter-turn rotation."""
    out_w, out_h = rotated_size(size, rotation)
    window: FrameWindow = centered_window(float(lens.intrinsics[0, 0]), out_h, tilt)
    return CylindricalReprojection(lens, (out_w, out_h), window, rotation=rotation, tilt=tilt, roll=roll, source_size=size)
