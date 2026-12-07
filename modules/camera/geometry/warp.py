"""The warp from the sensor's frame to the delivered one: the reprojection it makes, its mesh and the rows it covers
per column."""

import math

import numpy as np

from ..settings import Projection
from .frame_window import FrameWindow, centered_window, frame_window
from .lens import source_lens
from .reprojection import CylindricalReprojection, EquidistantLens, FlatLens, PerspectiveReprojection, Reprojection, \
    rotated_size

WARP_MESH: int = 32             # mesh points per side: 16 is already sub-pixel, 32 holds 0.23 px on a 4056 px frame


def warp_reprojection(
    src_size: tuple[int, int],
    out_size: tuple[int, int],
    mode_width: int,
    fov: float,
    view_tilt: float,
    lens: tuple[float, float, float] | None = None,
    rotation: float = 0.0,
    tilt: float | None = None,
    roll: float = 0.0,
    projection: Projection = Projection.CYLINDRICAL,
) -> Reprojection:
    """The warp's reprojection: the equidistant sensor, its unit's `lens` (focal px/rad, cx, cy), turned by its
    `rotation` (°), the camera's `tilt` and `roll` (°) undone, `tilt` `view_tilt` when not given, shown in its
    `projection` through its window (`warp_window`); without `lens`, a cylindrical's nominal one from `fov`. Without a
    field, or a perspective without `lens`, the frame handed through, cut from the center."""
    tilt = view_tilt if tilt is None else tilt
    window: FrameWindow = warp_window(src_size, out_size, mode_width, fov, view_tilt, lens, rotation, tilt, projection)
    if projection == Projection.PERSPECTIVE:
        if lens is None or lens[0] <= 0.0:
            return _handed_on(src_size, out_size)
        intrinsics: np.ndarray = np.array([[window.focal, 0.0, (out_size[0] - 1) / 2.0],
                                           [0.0, window.focal, window.horizon_px],
                                           [0.0, 0.0, 1.0]])
        return PerspectiveReprojection(EquidistantLens(*lens), out_size, intrinsics, rotation=rotation, tilt=tilt,
                                       roll=roll, source_size=src_size)
    source: EquidistantLens = EquidistantLens(*source_lens(src_size, mode_width, fov, lens))
    if window.focal <= 0.0 or source.focal <= 0.0:
        return _handed_on(src_size, out_size)
    return CylindricalReprojection(source, out_size, window, rotation=rotation, tilt=tilt, roll=roll, source_size=src_size)


def warp_window(
    src_size: tuple[int, int],
    out_size: tuple[int, int],
    mode_width: int,
    fov: float,
    view_tilt: float,
    lens: tuple[float, float, float] | None,
    rotation: float,
    tilt: float,
    projection: Projection,
) -> FrameWindow:
    """The rows the warp delivers. Cylindrical: spanning `fov` across `mode_width`, looking at `view_tilt` and sized by
    the nominal sensor as the level world sees it through the rotation (`rotated_size`), the same on every unit.
    Perspective: a level view at the lens's focal, its center looking at the `tilt` it undoes, where the sensor looks
    (`centered_window`); `fov` is not in it. A perspective without `lens` has no window."""
    if projection == Projection.PERSPECTIVE:
        if lens is None or lens[0] <= 0.0:
            return FrameWindow(0.0, 0.0, (out_size[1] - 1) / 2.0, 0.0)
        return centered_window(lens[0], out_size[1], tilt)
    return frame_window(rotated_size(src_size, rotation), out_size, mode_width, fov, view_tilt)


def _handed_on(src_size: tuple[int, int], out_size: tuple[int, int]) -> Reprojection:
    """The frame as it is, cut from its center to `out_size`; it has no lens."""
    return PerspectiveReprojection(FlatLens(_centered(src_size)), out_size, _centered(out_size), source_size=src_size,
                                   has_lens=False)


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
