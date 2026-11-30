"""The reprojection: a camera's frame as a level virtual camera sees it, from the lens, the orientation and the
projection; the map from the straight image to the source, its depth scale, and points both ways.

Points also come homogeneous, (x·w, y·w, w): a flat lens's pixels are its rays through the intrinsics, and a
perspective's straight pixels its level rays through its own, so the map of a perspective view from a flat lens is
linear in them, and a mesh of it read bilinearly is exact (`map_homogeneous`, `forward_homogeneous`)."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np

from .frame_window import FrameWindow

MIN_RAY_Z: float = 1e-6             # a ray at or behind a flat lens's plane lands this far off, outside the frame
MIN_CORNER_SCALE: float = 0.1       # a frame corner past the horizon has no place in the level picture


def _pixels(homogeneous: np.ndarray) -> np.ndarray:
    """Homogeneous points (N, 3) as points (N, 2); one at or behind w 0 lands far outside."""
    return homogeneous[..., :2] / np.maximum(homogeneous[..., 2:3], MIN_RAY_Z)


class Lens(Protocol):
    """A lens: camera rays (N, 3) of any length, x right, y down, z ahead, to homogeneous source pixels (N, 3), and
    source pixels (N, 2) to rays."""

    def homogeneous(self, rays: np.ndarray) -> np.ndarray: ...

    def rays(self, pixels: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class EquidistantLens:
    """An equidistant lens: a pixel's distance from (`cx`, `cy`) is its ray's angle off the axis times `focal`
    (px/rad); `source_lens`'s three numbers. Its rays are unit rays, its homogeneous pixels of w 1."""
    focal: float
    cx: float
    cy: float

    def homogeneous(self, rays: np.ndarray) -> np.ndarray:
        unit: np.ndarray = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        radius: np.ndarray = np.arccos(np.clip(unit[..., 2], -1.0, 1.0)) * self.focal
        psi: np.ndarray = np.arctan2(unit[..., 1], unit[..., 0])
        return np.stack([self.cx + radius * np.cos(psi), self.cy + radius * np.sin(psi), np.ones_like(radius)], axis=-1)

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        dx: np.ndarray = pixels[..., 0] - self.cx
        dy: np.ndarray = pixels[..., 1] - self.cy
        theta: np.ndarray = np.hypot(dx, dy) / self.focal
        psi: np.ndarray = np.arctan2(dy, dx)
        sin_t: np.ndarray = np.sin(theta)
        return np.stack([sin_t * np.cos(psi), sin_t * np.sin(psi), np.cos(theta)], axis=-1)


@dataclass(frozen=True)
class FlatLens:
    """A flat (rectilinear) lens of 3x3 `intrinsics` in px: an undistorted frame. Its rays have z 1, its homogeneous
    pixels are the rays through the intrinsics."""
    intrinsics: np.ndarray

    def homogeneous(self, rays: np.ndarray) -> np.ndarray:
        return rays @ self.intrinsics.T

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        homogeneous: np.ndarray = np.concatenate([pixels, np.ones(pixels.shape[:-1] + (1,))], axis=-1)
        rays: np.ndarray = homogeneous @ np.linalg.inv(self.intrinsics).T
        return rays / rays[..., 2:3]


def camera_rotation(rotation: float, tilt: float, roll: float) -> np.ndarray:
    """The rotation (3x3) of a level ray into the camera's frame: the camera aimed `tilt` (°) up, then turned
    about its lens axis by `rotation` plus `roll` (°), positive turning gravity toward the camera's +x."""
    t: float = math.radians(tilt)
    turn: float = math.radians(rotation + roll)
    cos_t, sin_t = math.cos(t), math.sin(t)
    cos_r, sin_r = math.cos(turn), math.sin(turn)
    pitch: np.ndarray = np.array([[1.0, 0.0, 0.0], [0.0, cos_t, sin_t], [0.0, -sin_t, cos_t]])
    about_axis: np.ndarray = np.array([[cos_r, sin_r, 0.0], [-sin_r, cos_r, 0.0], [0.0, 0.0, 1.0]])
    return about_axis @ pitch


class Reprojection(ABC):
    """A camera's frame shown as a level virtual camera sees it: the `lens` the source has, the camera's
    orientation (`rotation`, `tilt`, `roll`, °), and the projection a subclass gives. Points are pixels: the straight
    image's in its subclass's terms, the source's in the lens's. `has_lens` False: the frame's lens is not known, and
    `lens` and the view stand for its pixels alone."""

    def __init__(self, lens: Lens, size: tuple[int, int], rotation: float = 0.0, tilt: float = 0.0,
                 roll: float = 0.0, *, source_size: tuple[int, int], has_lens: bool = True) -> None:
        self.lens: Lens = lens
        self.has_lens: bool = has_lens
        self.size: tuple[int, int] = size           # the straight image, px
        self.source_size: tuple[int, int] = source_size     # the frame it straightens, px
        self.rotation: float = rotation
        self.tilt: float = tilt
        self.roll: float = roll
        self.rotation_matrix: np.ndarray = camera_rotation(rotation, tilt, roll)

    @abstractmethod
    def level_rays(self, points: np.ndarray) -> np.ndarray:
        """Straight-image points (N, 2) to level rays (N, 3), of the length the projection's homogeneous points
        are linear in."""

    @abstractmethod
    def straight_homogeneous(self, rays: np.ndarray) -> np.ndarray:
        """Level rays (N, 3) of any length to homogeneous straight-image points (N, 3)."""

    @abstractmethod
    def straight_depth(self, rays: np.ndarray) -> np.ndarray:
        """The depth the straight image keeps of a level ray's point, per unit of the ray's length."""

    def map(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """The source pixel each straight pixel of the grid `ys` x `xs` reads: (len(ys), len(xs), 2)."""
        return self.source_points(_grid(xs, ys))

    def map_homogeneous(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """The map at the grid `ys` x `xs`, homogeneous: (len(ys), len(xs), 3)."""
        return self.lens.homogeneous(self.level_rays(_grid(xs, ys)) @ self.rotation_matrix.T)

    def forward_homogeneous(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """At the source's grid `ys` x `xs`, the homogeneous straight point each pixel goes to and its depth scale:
        (len(ys), len(xs), 4)."""
        camera: np.ndarray = self.lens.rays(_grid(xs, ys))
        level: np.ndarray = camera @ self.rotation_matrix
        return np.concatenate([self.straight_homogeneous(level), self._scale(level, camera)[..., None]], axis=-1)

    def depth_scale(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Per straight pixel of the grid `ys` x `xs`, its depth over the source's z-depth of the same point:
        (len(ys), len(xs))."""
        level: np.ndarray = self.level_rays(_grid(xs, ys))
        return self._scale(level, level @ self.rotation_matrix.T)

    def source_points(self, points: np.ndarray) -> np.ndarray:
        """Straight-image points (N, 2) to the source pixels they read."""
        return _pixels(self.lens.homogeneous(self.level_rays(np.asarray(points, dtype=np.float64)) @ self.rotation_matrix.T))

    def straight_points(self, points: np.ndarray) -> np.ndarray:
        """Source pixels (N, 2) to where the straight image shows them."""
        camera: np.ndarray = self.lens.rays(np.asarray(points, dtype=np.float64))
        return _pixels(self.straight_homogeneous(camera @ self.rotation_matrix))

    def source_depth_scale(self, points: np.ndarray) -> np.ndarray:
        """Per source pixel (N, 2), the straight image's depth over the source's z-depth of its point."""
        camera: np.ndarray = self.lens.rays(np.asarray(points, dtype=np.float64))
        return self._scale(camera @ self.rotation_matrix, camera)

    def _scale(self, level: np.ndarray, camera: np.ndarray) -> np.ndarray:
        return self.straight_depth(level) / np.maximum(camera[..., 2], MIN_RAY_Z)


def _grid(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """The points of the grid `ys` x `xs`: (len(ys), len(xs), 2)."""
    grid_x, grid_y = np.meshgrid(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))
    return np.stack([grid_x, grid_y], axis=-1)


class CylindricalReprojection(Reprojection):
    """A panorama: a column is a bearing, `window.focal` px per radian about the center column, and a row the
    tangent of its elevation (`FrameWindow`); its depth is the radius, the horizontal distance from the camera."""

    def __init__(self, lens: Lens, size: tuple[int, int], window: FrameWindow, rotation: float = 0.0,
                 tilt: float = 0.0, roll: float = 0.0, *, source_size: tuple[int, int]) -> None:
        super().__init__(lens, size, rotation, tilt, roll, source_size=source_size)
        self.window: FrameWindow = window

    def level_rays(self, points: np.ndarray) -> np.ndarray:
        focal: float = self.window.focal
        bearing: np.ndarray = (points[..., 0] - (self.size[0] - 1.0) / 2.0) / focal
        elevation: np.ndarray = np.arctan((self.window.horizon_px - points[..., 1]) / focal)
        cos_e: np.ndarray = np.cos(elevation)
        return np.stack([cos_e * np.sin(bearing), -np.sin(elevation), cos_e * np.cos(bearing)], axis=-1)

    def straight_homogeneous(self, rays: np.ndarray) -> np.ndarray:
        focal: float = self.window.focal
        radius: np.ndarray = np.hypot(rays[..., 0], rays[..., 2])
        column: np.ndarray = (self.size[0] - 1.0) / 2.0 + focal * np.arctan2(rays[..., 0], rays[..., 2])
        row: np.ndarray = self.window.horizon_px + focal * rays[..., 1] / np.maximum(radius, MIN_RAY_Z)
        return np.stack([column, row, np.ones_like(column)], axis=-1)

    def straight_depth(self, rays: np.ndarray) -> np.ndarray:
        return np.hypot(rays[..., 0], rays[..., 2])


class PerspectiveReprojection(Reprojection):
    """One level view with straight lines straight, of 3x3 `intrinsics` in px; its depth is the z-depth along the
    level forward axis."""

    def __init__(self, lens: Lens, size: tuple[int, int], intrinsics: np.ndarray, rotation: float = 0.0,
                 tilt: float = 0.0, roll: float = 0.0, *, source_size: tuple[int, int], has_lens: bool = True) -> None:
        super().__init__(lens, size, rotation, tilt, roll, source_size=source_size, has_lens=has_lens)
        self.intrinsics: np.ndarray = np.asarray(intrinsics, dtype=np.float64)
        self._view: FlatLens = FlatLens(self.intrinsics)

    @classmethod
    def fitted(cls, lens: FlatLens, size: tuple[int, int], rotation: float = 0.0, tilt: float = 0.0,
               roll: float = 0.0, *, has_lens: bool = True) -> 'PerspectiveReprojection':
        """A flat frame of `size` shown level at its own focal, the level picture's height fitted to the straight
        image's and centered across it; the straight image is `size`, its sides and its focals swapped for a
        quarter-turn rotation."""
        width, height = size
        out_w, out_h = rotated_size(size, rotation)
        rotation_matrix: np.ndarray = camera_rotation(rotation, tilt, roll)
        corners: np.ndarray = np.array([[0.0, 0.0, 1.0], [width, 0.0, 1.0], [width, height, 1.0], [0.0, height, 1.0]])
        rays: np.ndarray = corners @ np.linalg.inv(lens.intrinsics).T
        view: np.ndarray = lens.intrinsics.copy()           # the lens seen through the rotation
        view[0, 0], view[1, 1] = rotated_size((view[0, 0], view[1, 1]), rotation)
        projected: np.ndarray = (rays @ rotation_matrix) @ view.T
        x, y = (projected[:, :2] / np.maximum(projected[:, 2:3], MIN_CORNER_SCALE)).T
        span_x, span_y = float(x.max() - x.min()), float(y.max() - y.min())
        scale: float = out_h / span_y
        fit: np.ndarray = np.array([[scale, 0.0, (out_w - scale * span_x) / 2.0 - scale * float(x.min())],
                                    [0.0, scale, -scale * float(y.min())],
                                    [0.0, 0.0, 1.0]])
        return cls(lens, (out_w, out_h), fit @ view, rotation, tilt, roll, source_size=size, has_lens=has_lens)

    def homography(self) -> np.ndarray:
        """The map from a flat lens as one matrix, 3x3, `K R K'⁻¹`: a straight pixel to the source pixel it reads, both
        homogeneous, as `map_homogeneous` gives it up to its scale; a frame of `w` px runs from 0 to `w`."""
        assert isinstance(self.lens, FlatLens)      # an equidistant lens's map is no homography
        return self.lens.intrinsics @ self.rotation_matrix @ np.linalg.inv(self.intrinsics)

    def level_rays(self, points: np.ndarray) -> np.ndarray:
        return self._view.rays(points)

    def straight_homogeneous(self, rays: np.ndarray) -> np.ndarray:
        return self._view.homogeneous(rays)

    def straight_depth(self, rays: np.ndarray) -> np.ndarray:
        return rays[..., 2]


def straight_field(reprojection: Reprojection | None, intrinsics: list[list[float]] | None, width: int) -> float:
    """The horizontal field (°) a frame's straight image of `width` px spans as a pinhole of its focal, centered: a
    perspective's at its focal; the lens's own (`intrinsics`) where the frame is handed on as it is (no
    `reprojection`); a panorama's its angle. NaN without a lens."""
    focal: float = math.nan
    if reprojection is not None and not reprojection.has_lens:
        return math.nan
    if isinstance(reprojection, CylindricalReprojection):
        return math.degrees(width / reprojection.window.focal) if reprojection.window.focal > 0.0 else math.nan
    if isinstance(reprojection, PerspectiveReprojection):
        focal = float(reprojection.intrinsics[0, 0])
    elif intrinsics is not None:
        focal = intrinsics[0][0]
    return math.degrees(2.0 * math.atan(width / (2.0 * focal))) if focal > 0.0 else math.nan


def rotated_size[T: (int, float)](size: tuple[T, T], rotation: float) -> tuple[T, T]:
    """A frame's size seen through its rotation: the sides swapped for a quarter turn; a lens's focals likewise."""
    return (size[1], size[0]) if round(rotation / 90.0) % 2 else size


def turns(rotation: float) -> bool:
    """A rotation that turns the frame, by a quarter or more."""
    return round(rotation / 90.0) % 4 != 0


@lru_cache(maxsize=16)
def rotation_reprojection(size: tuple[int, int], rotation: float) -> 'PerspectiveReprojection | None':
    """A frame of `size` whose lens is not known turned by its rotation alone, about its center: an exact turn of its
    pixels (`has_lens` False); None for no turn. One object per size and rotation, so a consumer keeps what it derives
    from it."""
    if not turns(rotation):
        return None
    width, height = size
    pixels: FlatLens = FlatLens(np.array([[1.0, 0.0, width / 2.0], [0.0, 1.0, height / 2.0], [0.0, 0.0, 1.0]]))
    return PerspectiveReprojection.fitted(pixels, size, rotation=rotation, has_lens=False)
