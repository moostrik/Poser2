"""The OAK-D's warp meshes as its Warp node takes them: the geometry's mesh points as depthai points (CAMERA.md, the
OAK-D)."""

import logging

import depthai as dai
import numpy as np

from ..geometry import MountConfig, Reprojection, WARP_MESH, warp_reprojection, warp_mesh, lens_reach_report
from ..oak_device import ToSensor

logger = logging.getLogger(__name__)

LENS_REACH_WARNING: float = 3.0     # px black at an edge over which the lens reach warns


def find_warp(
    src_size: tuple[int, int],
    out_size: tuple[int, int],
    mode_width: int,
    mount: MountConfig,
    mesh_w: int = WARP_MESH,
    mesh_h: int = WARP_MESH,
) -> list[dai.Point2f]:
    """The warp's mesh (`warp_mesh`) as the Warp node's depthai points."""
    return _points(warp_mesh(warp_reprojection_of(src_size, out_size, mode_width, mount), mount.mirror, mesh_w, mesh_h))


def frame_to_sensor(src_size: tuple[int, int], out_size: tuple[int, int], mode_width: int,
                    mount: MountConfig) -> ToSensor:
    """A fraction of the delivered frame to the sensor's pixels, through the warp and its mirror."""
    reprojection: Reprojection = warp_reprojection_of(src_size, out_size, mode_width, mount)
    last_x, last_y = out_size[0] - 1.0, out_size[1] - 1.0

    def to_sensor(x: float, y: float) -> tuple[float, float]:
        column: float = (1.0 - x) * last_x if mount.mirror else x * last_x
        point: np.ndarray = reprojection.source_points(np.array([[column, y * last_y]]))[0]
        return float(point[0]), float(point[1])
    return to_sensor


def warp_reprojection_of(src_size: tuple[int, int], out_size: tuple[int, int], mode_width: int,
                         mount: MountConfig) -> Reprojection:
    """The warp's reprojection for this mount, on the device as its mesh or on the PC (HOST)."""
    return warp_reprojection(src_size, out_size, mode_width, mount.fov_h, mount.view_tilt, mount.lens_fov,
                             mount.lens_center, mount.mount, mount.tilt, mount.roll, mount.projection)


def clip_warp_mesh(
    src_size: tuple[int, int],
    out_size: tuple[int, int],
    mode_width: int,
    mount: MountConfig,
) -> tuple[list[dai.Point2f], int, int]:
    """The warp mesh for a raw clip (`ChunkInfo.straightened` False), with its mesh size: a raw clip is the sensor through the mount and
    the mirror it was shot with, so its mesh is the live one read through those, at the mount's tilt and roll. A
    quarter-turn mount refuses: a raw clip is the sensor's size."""
    if round(mount.mount / 90.0) % 2:
        raise ValueError(f"a raw clip at mount {mount.mount} is not built: a quarter turn changes the clip's size")
    src_w, src_h = src_size
    upside_down: bool = round(mount.mount / 180.0) % 2 == 1
    mesh: list[dai.Point2f] = []
    for point in find_warp(src_size, out_size, mode_width, mount):
        x, y = point.x, point.y
        if upside_down:
            x, y = (src_w - 1) - x, (src_h - 1) - y
        if mount.mirror:
            x = (src_w - 1) - x
        mesh.append(dai.Point2f(x, y))
    return mesh, WARP_MESH, WARP_MESH


def build_warp_mesh(
    src_size: tuple[int, int],
    out_size: tuple[int, int],
    mode_width: int,
    mount: MountConfig,
) -> tuple[list[dai.Point2f], int, int]:
    """The warp's mesh, (mesh, mesh_w, mesh_h) for `setWarpMesh`, the lens's reach logged."""
    _log_lens_reach(src_size, mode_width, mount)
    return find_warp(src_size, out_size, mode_width, mount), WARP_MESH, WARP_MESH


def _log_lens_reach(src_size: tuple[int, int], mode_width: int, mount: MountConfig) -> None:
    """The lens reach's report, a warning when the black edge is wider than `LENS_REACH_WARNING`."""
    report = lens_reach_report(src_size, mode_width, mount)
    if report is not None:
        message, pixels = report
        (logger.warning if pixels > LENS_REACH_WARNING else logger.info)(message)


def _points(points: list[tuple[float, float]]) -> list[dai.Point2f]:
    return [dai.Point2f(x, y) for x, y in points]
