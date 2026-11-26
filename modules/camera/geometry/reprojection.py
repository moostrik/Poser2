"""The reprojection: a camera's frame as a level virtual camera sees it, from the lens, the orientation and the
projection; the map from the straight image to the source, its depth scale, and points both ways."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .frame_window import FrameWindow

MIN_RAY_Z: float = 1e-6             # a ray at or behind a flat lens's plane lands this far off, outside the frame
MIN_CORNER_SCALE: float = 0.1       # a frame corner past the horizon has no place in the level picture


class Lens(Protocol):
    """A lens: camera rays (N, 3), x right, y down, z ahead, to source pixels (N, 2) and back."""

    def pixels(self, rays: np.ndarray) -> np.ndarray: ...

    def rays(self, pixels: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class EquidistantLens:
    """An equidistant lens: a pixel's distance from (`cx`, `cy`) is its ray's angle off the axis times `focal`
    (px/rad); `source_lens`'s three numbers."""
    focal: float
    cx: float
    cy: float

    def pixels(self, rays: np.ndarray) -> np.ndarray:
        unit: np.ndarray = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        radius: np.ndarray = np.arccos(np.clip(unit[..., 2], -1.0, 1.0)) * self.focal
        psi: np.ndarray = np.arctan2(unit[..., 1], unit[..., 0])
        return np.stack([self.cx + radius * np.cos(psi), self.cy + radius * np.sin(psi)], axis=-1)

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        dx: np.ndarray = pixels[..., 0] - self.cx
        dy: np.ndarray = pixels[..., 1] - self.cy
        theta: np.ndarray = np.hypot(dx, dy) / self.focal
        psi: np.ndarray = np.arctan2(dy, dx)
        sin_t: np.ndarray = np.sin(theta)
        return np.stack([sin_t * np.cos(psi), sin_t * np.sin(psi), np.cos(theta)], axis=-1)


@dataclass(frozen=True)
class FlatLens:
    """A flat (rectilinear) lens of 3x3 `intrinsics` in px: an undistorted frame."""
    intrinsics: np.ndarray

    def pixels(self, rays: np.ndarray) -> np.ndarray:
        projected: np.ndarray = rays @ self.intrinsics.T
        z: np.ndarray = np.maximum(projected[..., 2:3], MIN_RAY_Z)
        return projected[..., :2] / z

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        homogeneous: np.ndarray = np.concatenate([pixels, np.ones(pixels.shape[:-1] + (1,))], axis=-1)
        rays: np.ndarray = homogeneous @ np.linalg.inv(self.intrinsics).T
        return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def camera_rotation(mount: float, tilt: float, roll: float) -> np.ndarray:
    """The rotation (3x3) of a level ray into the camera's frame: the camera aimed `tilt` (°) up, then turned
    about its lens axis by `mount` plus `roll` (°), positive turning gravity toward the camera's +x."""
    t: float = math.radians(tilt)
    turn: float = math.radians(mount + roll)
    cos_t, sin_t = math.cos(t), math.sin(t)
    cos_r, sin_r = math.cos(turn), math.sin(turn)
    pitch: np.ndarray = np.array([[1.0, 0.0, 0.0], [0.0, cos_t, sin_t], [0.0, -sin_t, cos_t]])
    about_axis: np.ndarray = np.array([[cos_r, sin_r, 0.0], [-sin_r, cos_r, 0.0], [0.0, 0.0, 1.0]])
    return about_axis @ pitch


class Reprojection(ABC):
    """A camera's frame shown as a level virtual camera sees it: the `lens` the source has, the camera's
    orientation (`mount`, `tilt`, `roll`, °), and the projection a subclass gives. Points are pixels: the straight
    image's in its subclass's terms, the source's in the lens's."""

    def __init__(self, lens: Lens, size: tuple[int, int], mount: float = 0.0, tilt: float = 0.0,
                 roll: float = 0.0) -> None:
        self.lens: Lens = lens
        self.size: tuple[int, int] = size           # the straight image, px
        self.mount: float = mount
        self.tilt: float = tilt
        self.roll: float = roll
        self.rotation: np.ndarray = camera_rotation(mount, tilt, roll)

    @abstractmethod
    def level_rays(self, points: np.ndarray) -> np.ndarray:
        """Straight-image points (N, 2) to level rays (N, 3)."""

    @abstractmethod
    def straight_from_rays(self, rays: np.ndarray) -> np.ndarray:
        """Level rays (N, 3) to straight-image points (N, 2)."""

    @abstractmethod
    def straight_depth(self, rays: np.ndarray) -> np.ndarray:
        """The depth the straight image keeps of a unit level ray's point at distance 1."""

    def map(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """The source pixel each straight pixel of the grid `ys` x `xs` reads: (len(ys), len(xs), 2)."""
        grid_x, grid_y = np.meshgrid(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))
        return self.source_points(np.stack([grid_x, grid_y], axis=-1))

    def depth_scale(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Per straight pixel of the grid `ys` x `xs`, its depth over the source's z-depth of the same point:
        (len(ys), len(xs))."""
        grid_x, grid_y = np.meshgrid(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))
        level: np.ndarray = self.level_rays(np.stack([grid_x, grid_y], axis=-1))
        return self._scale(level, level @ self.rotation.T)

    def source_points(self, points: np.ndarray) -> np.ndarray:
        """Straight-image points (N, 2) to the source pixels they read."""
        return self.lens.pixels(self.level_rays(np.asarray(points, dtype=np.float64)) @ self.rotation.T)

    def straight_points(self, points: np.ndarray) -> np.ndarray:
        """Source pixels (N, 2) to where the straight image shows them."""
        camera: np.ndarray = self.lens.rays(np.asarray(points, dtype=np.float64))
        return self.straight_from_rays(camera @ self.rotation)

    def source_depth_scale(self, points: np.ndarray) -> np.ndarray:
        """Per source pixel (N, 2), the straight image's depth over the source's z-depth of its point."""
        camera: np.ndarray = self.lens.rays(np.asarray(points, dtype=np.float64))
        return self._scale(camera @ self.rotation, camera)

    def _scale(self, level: np.ndarray, camera: np.ndarray) -> np.ndarray:
        unit: np.ndarray = np.linalg.norm(camera, axis=-1)
        return self.straight_depth(level / unit[..., None]) * unit / np.maximum(camera[..., 2], MIN_RAY_Z)


class CylindricalReprojection(Reprojection):
    """A panorama: a column is a bearing, `window.focal` px per radian about the center column, and a row the
    tangent of its elevation (`FrameWindow`); its depth is the radius, the horizontal distance from the camera."""

    def __init__(self, lens: Lens, size: tuple[int, int], window: FrameWindow, mount: float = 0.0,
                 tilt: float = 0.0, roll: float = 0.0) -> None:
        super().__init__(lens, size, mount, tilt, roll)
        self.window: FrameWindow = window

    def level_rays(self, points: np.ndarray) -> np.ndarray:
        focal: float = self.window.focal
        bearing: np.ndarray = (points[..., 0] - (self.size[0] - 1.0) / 2.0) / focal
        elevation: np.ndarray = np.arctan((self.window.horizon_px - points[..., 1]) / focal)
        cos_e: np.ndarray = np.cos(elevation)
        return np.stack([cos_e * np.sin(bearing), -np.sin(elevation), cos_e * np.cos(bearing)], axis=-1)

    def straight_from_rays(self, rays: np.ndarray) -> np.ndarray:
        focal: float = self.window.focal
        radius: np.ndarray = np.hypot(rays[..., 0], rays[..., 2])
        column: np.ndarray = (self.size[0] - 1.0) / 2.0 + focal * np.arctan2(rays[..., 0], rays[..., 2])
        row: np.ndarray = self.window.horizon_px + focal * rays[..., 1] / np.maximum(radius, MIN_RAY_Z)
        return np.stack([column, row], axis=-1)

    def straight_depth(self, rays: np.ndarray) -> np.ndarray:
        return np.hypot(rays[..., 0], rays[..., 2])


class PerspectiveReprojection(Reprojection):
    """One level view with straight lines straight, of 3x3 `intrinsics` in px; its depth is the z-depth along the
    level forward axis."""

    def __init__(self, lens: Lens, size: tuple[int, int], intrinsics: np.ndarray, mount: float = 0.0,
                 tilt: float = 0.0, roll: float = 0.0) -> None:
        super().__init__(lens, size, mount, tilt, roll)
        self.intrinsics: np.ndarray = np.asarray(intrinsics, dtype=np.float64)
        self._view: FlatLens = FlatLens(self.intrinsics)

    @classmethod
    def fitted(cls, lens: FlatLens, size: tuple[int, int], mount: float = 0.0, tilt: float = 0.0,
               roll: float = 0.0) -> 'PerspectiveReprojection':
        """A flat frame of `size` shown level at its own focal, the level picture's height fitted to the frame's
        and centered across it."""
        width, height = size
        rotation: np.ndarray = camera_rotation(mount, tilt, roll)
        corners: np.ndarray = np.array([[0.0, 0.0, 1.0], [width, 0.0, 1.0], [width, height, 1.0], [0.0, height, 1.0]])
        rays: np.ndarray = corners @ np.linalg.inv(lens.intrinsics).T
        projected: np.ndarray = (rays @ rotation) @ lens.intrinsics.T
        x, y = (projected[:, :2] / np.maximum(projected[:, 2:3], MIN_CORNER_SCALE)).T
        span_x, span_y = float(x.max() - x.min()), float(y.max() - y.min())
        scale: float = height / span_y
        fit: np.ndarray = np.array([[scale, 0.0, (width - scale * span_x) / 2.0 - scale * float(x.min())],
                                    [0.0, scale, -scale * float(y.min())],
                                    [0.0, 0.0, 1.0]])
        return cls(lens, size, fit @ lens.intrinsics, mount, tilt, roll)

    def level_rays(self, points: np.ndarray) -> np.ndarray:
        return self._view.rays(points)

    def straight_from_rays(self, rays: np.ndarray) -> np.ndarray:
        return self._view.pixels(rays)

    def straight_depth(self, rays: np.ndarray) -> np.ndarray:
        return rays[..., 2]
