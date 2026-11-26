"""The tilt correction: the reprojection that shows a tilted camera's flat frame as a level camera's, and boxes and
keypoints through it."""

import math

import numpy as np

from modules.settings import BaseSettings, Field, Widget
from modules.utils import Rect

from ..settings import Projection
from .frame_window import FrameWindow
from .orientation import correction_roll, wrapped_angle
from .reprojection import CylindricalReprojection, FlatLens, PerspectiveReprojection, Reprojection, \
    mount_reprojection, mounted_size

TILT_STEP: float = 0.25             # ° the tilt moves before the frames are straightened anew
EDGE_POINTS: int = 9                # points per edge a box is moved by: its edges bend under a map that is no homography


class TiltCorrectionSettings(BaseSettings):
    """Straightening the frames for the camera's tilt: the IMU's tilt plus `offset`."""
    enabled: Field[bool]  = Field(False, widget=Widget.switch, description="Straighten color and depth for the camera's tilt")
    offset:  Field[float] = Field(0.0, min=-60.0, max=60.0, step=0.5, widget=Widget.slider, description="Added to the IMU's tilt (°)")


def straight_uv(reprojection: Reprojection, points: np.ndarray) -> np.ndarray:
    """uv points (N, 2) of the source frame, its size the straight image's through the mount, to uv of the straight
    image."""
    source: np.ndarray = np.array(mounted_size(reprojection.size, reprojection.mount), dtype=np.float64)
    size: np.ndarray = np.array(reprojection.size, dtype=np.float64)
    return reprojection.straight_points(np.asarray(points, dtype=np.float64) * source) / size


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
    """The current reprojection of a camera's frames from its flat lens through its `mount` (°), in its `projection`:
    perspective fitted to the frame (`PerspectiveReprojection.fitted`) or cylindrical (`cylindrical_view`); a new
    one only for a real change, so a consumer rebuilds what it derives only then. `tilt` and `roll` are the reading
    it was made for, the tilt before its `offset` and the roll less the mount (`correction_roll`); NaN for the mount
    alone."""

    def __init__(self, settings: TiltCorrectionSettings, mount: float = 0.0,
                 projection: Projection = Projection.PERSPECTIVE) -> None:
        self.settings: TiltCorrectionSettings = settings
        self.mount: float = mount
        self.projection: Projection = projection
        self.reprojection: Reprojection | None = None
        self.tilt: float = math.nan
        self.roll: float = math.nan
        self._angle: float = math.nan       # the tilt with its offset `reprojection` turns by
        self._size: tuple[int, int] | None = None

    def update(self, tilt: float, roll: float, intrinsics: list[list[float]] | None, size: tuple[int, int]) -> None:
        """`tilt` and `roll` are the IMU's, the roll holding the mount, NaN without a reading; with no tilt, no lens
        yet or the correction off, the frames are turned by the mount alone (`mount_reprojection`), and pass as they
        are at mount 0. A new reprojection when the tilt or the roll moves `TILT_STEP`."""
        # The frame's rows run opposite to the lens's and the IMU's: in the frame's rows a tilt is the opposite tilt
        # on the lens with its center row flipped, and a turn the opposite turn.
        if not self.settings.enabled or intrinsics is None or math.isnan(tilt):
            if not math.isnan(self.tilt) or self._size != size:
                self.reprojection = mount_reprojection(size, -self.mount)
                self.tilt = math.nan
                self.roll = math.nan
                self._size = size
            return
        angle: float = tilt + self.settings.offset
        turn: float = correction_roll(roll, self.mount)
        if (math.isnan(self.tilt) or abs(angle - self._angle) >= TILT_STEP
                or abs(wrapped_angle(turn - self.roll)) >= TILT_STEP or self._size != size):
            self.tilt = tilt
            self.roll = turn
            self._angle = angle
            self._size = size
            lens: np.ndarray = np.array(intrinsics, dtype=np.float64)
            lens /= lens[2, 2]
            lens[1, 2] = size[1] - lens[1, 2]
            if self.projection == Projection.CYLINDRICAL:
                self.reprojection = cylindrical_view(FlatLens(lens), size, mount=-self.mount, tilt=-angle, roll=-turn)
            else:
                self.reprojection = PerspectiveReprojection.fitted(FlatLens(lens), size, mount=-self.mount,
                                                                   tilt=-angle, roll=-turn)


def cylindrical_view(lens: FlatLens, size: tuple[int, int], mount: float = 0.0, tilt: float = 0.0,
                     roll: float = 0.0) -> CylindricalReprojection:
    """A flat frame of `size` shown as a panorama at its lens's focal, its center row the elevation the camera looks
    at; the straight image is `size`, its sides swapped for a quarter-turn mount."""
    out_w, out_h = mounted_size(size, mount)
    focal: float = float(lens.intrinsics[0, 0])
    horizon: float = (out_h - 1) / 2.0 + focal * math.tan(math.radians(tilt))
    window: FrameWindow = FrameWindow(math.degrees(math.atan((horizon - (out_h - 1)) / focal)),
                                      math.degrees(math.atan(horizon / focal)), horizon, focal)
    return CylindricalReprojection(lens, (out_w, out_h), window, mount=mount, tilt=tilt, roll=roll)
