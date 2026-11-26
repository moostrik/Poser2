"""The tilt correction: the reprojection that shows a tilted camera's flat frame as a level camera's, and boxes and
keypoints through it."""

import math

import numpy as np

from modules.settings import BaseSettings, Field, Widget
from modules.utils import Rect

from .reprojection import FlatLens, PerspectiveReprojection, Reprojection

TILT_STEP: float = 0.25             # ° the tilt moves before the frames are straightened anew
EDGE_POINTS: int = 9                # points per edge a box is moved by: its edges bend under a map that is no homography


class TiltCorrectionSettings(BaseSettings):
    """Straightening the frames for the camera's tilt: the IMU's tilt plus `offset`."""
    enabled: Field[bool]  = Field(False, widget=Widget.switch, description="Straighten color and depth for the camera's tilt")
    offset:  Field[float] = Field(0.0, min=-60.0, max=60.0, step=0.5, widget=Widget.slider, description="Added to the IMU's tilt (°)")


def straight_uv(reprojection: Reprojection, points: np.ndarray) -> np.ndarray:
    """uv points (N, 2) of the source frame, its size the straight image's, to uv of the straight image."""
    size: np.ndarray = np.array(reprojection.size, dtype=np.float64)
    return reprojection.straight_points(np.asarray(points, dtype=np.float64) * size) / size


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
    """The current reprojection of a camera's frames, perspective from its flat lens; a new one only for a real
    change, so a consumer rebuilds what it derives only then."""

    def __init__(self, settings: TiltCorrectionSettings) -> None:
        self.settings: TiltCorrectionSettings = settings
        self.reprojection: Reprojection | None = None
        self._tilt: float = math.nan        # the angle `reprojection` was made for

    def update(self, tilt: float, intrinsics: list[list[float]] | None, size: tuple[int, int]) -> None:
        """`tilt` is the IMU's, NaN without a reading; with no reading, no lens yet or the correction off, there
        is no reprojection and frames pass straight."""
        if not self.settings.enabled or intrinsics is None or math.isnan(tilt):
            self.reprojection = None
            self._tilt = math.nan
            return
        angle: float = tilt + self.settings.offset
        if math.isnan(self._tilt) or abs(angle - self._tilt) >= TILT_STEP:
            self._tilt = angle
            # The frame's rows run opposite to the lens's and the IMU's: in the frame's rows it is the opposite tilt
            # on the lens with its center row flipped.
            lens: np.ndarray = np.array(intrinsics, dtype=np.float64)
            lens /= lens[2, 2]
            lens[1, 2] = size[1] - lens[1, 2]
            self.reprojection = PerspectiveReprojection.fitted(FlatLens(lens), size, tilt=-angle)
