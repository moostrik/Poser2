"""A camera frame as the contract hands it on: the image with its origin, kind and capture time."""

from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import TYPE_CHECKING

import cv2
import numpy as np

from modules.recording import SourceFrame
from modules.utils import Point2f, Quad

if TYPE_CHECKING:
    from .geometry import Reprojection


class FrameType(IntEnum):
    """The kinds of frame a source delivers; every frame callback gets every kind."""
    VIDEO = 1
    DEPTH = 2


@dataclass(frozen=True)
class ImuReading:
    """What the camera's IMU reported for one frame: tilt and roll (°, NaN without a reading)."""
    tilt: float
    roll: float


@dataclass(frozen=True)
class SensorReading:
    """What the camera's sensor reported for one frame: the exposure (µs) and ISO it was taken with."""
    exposure: int
    iso: int


@dataclass(frozen=True)
class DepthAlignment:
    """Where a depth frame's pixels land in the video frame."""
    intrinsics: list[list[float]]           # the depth camera's 3x3 lens, px
    color_intrinsics: list[list[float]]     # the video camera's 3x3 lens, px
    color_size: tuple[int, int]             # the video frame's size
    to_color: list[list[float]]             # the move from the depth camera to the video camera, 4x4, meters


@dataclass(frozen=True)
class CameraFrame:
    """One frame from one camera, as delivered. Who shows it applies what it carries, in this order: the reprojection
    (the rotation among it), then `mirror` (left to right): its way from the image as the sensor took it into the
    straight image. A straight frame has neither to do. A DEPTH frame is on its own camera's view, never straight."""
    cam_id: int
    kind: FrameType
    image: np.ndarray                       # BGR uint8 (H, W, 3) or gray (H, W); NV12 (H * 3 / 2, W) with `nv12`; DEPTH: uint16 mm, 0 none
    timestamp: float                        # its capture, s on `perf_counter`; its arrival where the backend cannot know it
    nv12: bool = False                      # packed NV12: the Y rows, then the interleaved UV rows
    reprojection: 'Reprojection | None' = None  # still to be straightened by, before the mirror
    mirror: bool = False                    # still to be mirrored left to right
    imu: ImuReading | None = None           # None from a camera without an IMU
    sensor: SensorReading | None = None     # None from a camera whose sensor reports nothing
    intrinsics: list[list[float]] | None = None     # its 3x3 lens, px
    alignment: DepthAlignment | None = None # a DEPTH frame on its own camera's view; None: on the video's already
    arrival: float | None = None            # its hand-over, s on `perf_counter`; None where `timestamp` is it
    confidence: np.ndarray | None = None    # DEPTH: uint8 (H, W) on the depth's view, higher surer; a DEPTH frame without one is dropped
    source_frame: SourceFrame | None = None # the recorded frame it is, from an OAK4 fed a recording
    straightened: bool = field(kw_only=True)    # in the straight image when delivered, straightened and mirrored

    def __post_init__(self) -> None:
        if self.straightened and (self.reprojection is not None or self.mirror):
            raise ValueError(f'camera {self.cam_id}: a straight frame carries no reprojection and no mirror')

    @property
    def size(self) -> tuple[int, int]:
        """The picture's (width, height), px: NV12's luma rows."""
        return (self.image.shape[1], self.image.shape[0] * 2 // 3 if self.nv12 else self.image.shape[0])


def bgr_frame(frame: CameraFrame) -> CameraFrame:
    """The frame with its NV12 image converted to BGR, for a consumer that keeps the image on the host; any other
    frame as it is. The straightening and the mirror stay to do."""
    if not frame.nv12:
        return frame
    return replace(frame, image=cv2.cvtColor(frame.image, cv2.COLOR_YUV2BGR_NV12), nv12=False)


def straight_image(frame: CameraFrame) -> np.ndarray:
    """The frame's image straightened by its reprojection and mirrored, in the frame's own layout: NV12 stays NV12,
    its chroma pairs kept pairs. A rotation alone turns the pixels exactly; another reprojection is drawn through its
    map, bilinear. A new array where there is something to do."""
    if frame.reprojection is None and not frame.mirror:
        return frame.image
    if not frame.nv12:
        return np.ascontiguousarray(_straight(frame.image, frame))
    width, rows = frame.size
    y: np.ndarray = _straight(frame.image[:rows], frame)
    uv: np.ndarray = _straight(frame.image[rows:].reshape(rows // 2, width // 2, 2), frame)    # a pair is one pixel
    return np.concatenate((y, uv.reshape(uv.shape[0], uv.shape[1] * 2)))


def _straight(image: np.ndarray, frame: CameraFrame) -> np.ndarray:
    """`image` (rows, columns, ...) straightened and mirrored as the frame says: a view for a rotation alone."""
    if frame.reprojection is not None:
        turns: int | None = _quarter_turns(frame.reprojection)
        if turns is not None:
            image = np.rot90(image, turns)
        else:
            image = _remapped(image, frame.reprojection)
    if frame.mirror:
        image = image[:, ::-1]
    return image


def _quarter_turns(reprojection: 'Reprojection') -> int | None:
    """The quarter turns `np.rot90` makes of a source the reprojection only turns, None for any other map."""
    size: np.ndarray = np.array(reprojection.size, dtype=np.float64)
    source: np.ndarray = np.array(reprojection.source_size, dtype=np.float64)
    points: np.ndarray = np.array([[0.5, 0.5], [size[0] - 0.5, 0.5], [0.5, size[1] - 0.5]])
    read: np.ndarray = reprojection.source_points(points)
    for turns in range(4):
        x, y = points[:, 0], points[:, 1]
        expected: np.ndarray = (np.column_stack([x, y]), np.column_stack([source[0] - y, x]),
                                np.column_stack([source[0] - x, source[1] - y]), np.column_stack([y, source[1] - x]))[turns]
        if np.allclose(read, expected, atol=1e-6):
            return turns
    return None


def _remapped(image: np.ndarray, reprojection: 'Reprojection') -> np.ndarray:
    """`image` (rows, columns, ...) drawn through the reprojection's map, at its own scale: an NV12 chroma plane at half
    the frame's size reads the map halved."""
    source: tuple[int, int] = reprojection.source_size
    scale: float = image.shape[1] / source[0]
    width, height = round(reprojection.size[0] * scale), round(reprojection.size[1] * scale)
    xs: np.ndarray = (np.arange(width) + 0.5) / scale
    ys: np.ndarray = (np.arange(height) + 0.5) / scale
    read: np.ndarray = (reprojection.map(xs, ys) * scale - 0.5).astype(np.float32)
    return cv2.remap(image, read[..., 0], read[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def straight_corners(frame: CameraFrame) -> Quad:
    """Where in the frame's image (0..1, the origin top-left) each corner of the straight image comes from: its top
    left, top right, bottom right and bottom left, through the reprojection and the mirror."""
    corners: np.ndarray = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    if frame.mirror:
        corners[:, 0] = 1.0 - corners[:, 0]
    if frame.reprojection is not None:
        size: np.ndarray = np.array(frame.reprojection.size, dtype=np.float64)
        source: np.ndarray = np.array(frame.reprojection.source_size, dtype=np.float64)
        corners = frame.reprojection.source_points(corners * size) / source
    points: list[Point2f] = [Point2f(float(x), float(y)) for x, y in corners]
    return Quad(points[0], points[1], points[2], points[3])
