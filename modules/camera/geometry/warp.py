"""The warp from the sensor's frame to the delivered one: the reprojection it makes, its mesh, the rows it covers per
column, and the keystone's mesh."""

import math

import cv2
import numpy as np

from .frame_window import frame_window
from .lens import source_lens
from .reprojection import CylindricalReprojection, EquidistantLens, FlatLens, PerspectiveReprojection, Reprojection, \
    mounted_sensor

WARP_MESH: int = 32             # mesh points per side: 16 is already sub-pixel, 32 holds 0.23 px on a 4056 px frame


def warp_reprojection(
    src_size: tuple[int, int],
    out_size: tuple[int, int],
    mode_width: int,
    fov_h: float,
    view_tilt: float,
    lens_fov: float = 0.0,
    lens_center: tuple[float, float] = (0.0, 0.0),
    mount: float = 0.0,
    tilt: float | None = None,
    roll: float = 0.0,
) -> Reprojection:
    """The warp's reprojection: the equidistant sensor, turned by its `mount` (°), shown cylindrical, a column one
    bearing and a row one tangent of elevation, the camera's `tilt` and `roll` (°) undone, `tilt` `view_tilt` when
    not given; the window looks at `view_tilt`, sized by the sensor as the level world sees it through the mount
    (`mounted_sensor`). Without a field, the frame handed through, cut from the center."""
    lens: EquidistantLens = EquidistantLens(*source_lens(src_size, mode_width, fov_h, lens_fov, lens_center))
    sensor, center = mounted_sensor(src_size, lens_center, mount)
    window = frame_window(sensor, out_size, mode_width, fov_h, view_tilt, lens_fov, center)
    if window.focal <= 0.0 or lens.focal <= 0.0:
        return PerspectiveReprojection(FlatLens(_centered(src_size)), out_size, _centered(out_size))
    return CylindricalReprojection(lens, out_size, window, mount=mount, tilt=view_tilt if tilt is None else tilt,
                                   roll=roll)


def _centered(size: tuple[int, int]) -> np.ndarray:
    """A flat lens of 1 px focal centered on a frame of `size`: a frame's pixels as they are."""
    return np.array([[1.0, 0.0, (size[0] - 1) / 2.0], [0.0, 1.0, (size[1] - 1) / 2.0], [0.0, 0.0, 1.0]])


def _grid(reprojection: Reprojection, xs: np.ndarray, ys: np.ndarray, mirror: bool) -> np.ndarray:
    """The map at the grid `ys` x `xs` of the delivered frame, mirrored as asked."""
    return reprojection.map((reprojection.size[0] - 1.0) - xs if mirror else xs, ys)


def warp_mesh(
    reprojection: Reprojection,
    mirror: bool = False,
    mesh_w: int = WARP_MESH,
    mesh_h: int = WARP_MESH,
) -> list[tuple[float, float]]:
    """The warp's mesh, row-major: the source pixel each output grid point reads, the output mirrored last."""
    out_w, out_h = reprojection.size
    grid: np.ndarray = _grid(reprojection, np.linspace(0.0, out_w - 1.0, mesh_w), np.linspace(0.0, out_h - 1.0, mesh_h),
                             mirror)
    return [(float(x), float(y)) for x, y in grid.reshape(-1, 2)]


def frame_coverage(reprojection: Reprojection, src_size: tuple[int, int], mirror: bool = False) -> np.ndarray:
    """Per output column the first and last row the sensor of `src_size` covers, in delivered order: (out_w, 2) int,
    (-1, -1) for a column without picture. Tens of ms: for open time."""
    src_w, src_h = src_size
    out_w, out_h = reprojection.size
    pts: np.ndarray = _grid(reprojection, np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64),
                            mirror)
    # A pixel's footprint is half a pixel either side of its index; the edge rows and columns
    # count as covered up to that, which also keeps float noise on an exact edge from losing them.
    inside: np.ndarray = np.asarray((pts[..., 0] >= -0.5) & (pts[..., 0] <= src_w - 0.5)
                                    & (pts[..., 1] >= -0.5) & (pts[..., 1] <= src_h - 0.5))
    # The black is an arch at the top or the bottom, so a column's covered rows are one run.
    covered: np.ndarray = np.asarray(inside.any(axis=0))
    first: np.ndarray = inside.argmax(axis=0)
    last: np.ndarray = out_h - 1 - inside[::-1, :].argmax(axis=0)
    return np.stack([np.where(covered, first, -1), np.where(covered, last, -1)], axis=1).astype(int)


def coverage_summary(coverage: np.ndarray, reprojection: Reprojection, mirror: bool = False) -> str:
    """One line for the open log: the rows covered at the center column, the seams (45° off axis, the worse
    side) and the edge columns."""
    out_w, out_h = reprojection.size

    def column(bearing: float) -> int:
        b: float = math.radians(bearing)
        point: np.ndarray = reprojection.straight_homogeneous(np.array([math.sin(b), 0.0, math.cos(b)]))
        x: float = float(point[0] / point[2])
        x = (out_w - 1) - x if mirror else x
        return int(round(min(max(x, 0.0), out_w - 1.0)))

    def span(columns: list[int]) -> str:
        rows = coverage[columns]
        if (rows[:, 0] < 0).any():
            return 'none'
        return f'{int(rows[:, 0].max())}-{int(rows[:, 1].min())}'

    return (f'rows covered of {out_h}: center {span([column(0.0)])}, '
            f'seams {span([column(-45.0), column(45.0)])}, '
            f'edges {span([0, out_w - 1])}')


def keystone_mesh_points(
    source_rect: tuple[float, float, float, float],
    offset: float,
    flip_h: bool,
    flip_v: bool,
    mesh_w: int,
    mesh_h: int,
) -> list[tuple[float, float]]:
    """The keystone's mesh, row-major: the source pixel each output grid point reads, for an output the size of
    `source_rect` (x, y, width, height) whose top edge is `offset` px narrower on each side and bottom edge as much
    wider, flipped as asked; the corners' homography, sampled on a `mesh_w` x `mesh_h` grid."""
    x, y, width, height = source_rect
    corners: np.ndarray = np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]], dtype=np.float32)
    keystoned: np.ndarray = np.array([[offset, 0], [width - offset, 0], [width + offset, height], [-offset, height]],
                                     dtype=np.float32)
    if flip_h:
        keystoned[:, 0] = width - keystoned[:, 0]
    if flip_v:
        keystoned[:, 1] = height - keystoned[:, 1]
    to_source: np.ndarray = np.linalg.inv(cv2.getPerspectiveTransform(corners, keystoned))
    grid_x, grid_y = np.meshgrid(np.linspace(0, width - 1, mesh_w), np.linspace(0, height - 1, mesh_h))
    points: np.ndarray = to_source @ np.stack([grid_x.ravel(), grid_y.ravel(), np.ones(grid_x.size)])
    points = points[:2] / points[2]
    return [(float(px), float(py)) for px, py in points.T]
