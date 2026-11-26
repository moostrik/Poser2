"""The OAK-D's warp meshes as its Warp node takes them: the geometry's mesh points as depthai points (CAMERA.md, the
OAK-D)."""

import logging

import depthai as dai

from ..geometry import MountConfig, WARP_MESH, warp_reprojection, warp_mesh, keystone_mesh_points, lens_reach_report

logger = logging.getLogger(__name__)

KEYSTONE_MESH_W: int = 2
KEYSTONE_MESH_H: int = 64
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
    reprojection = warp_reprojection(src_size, out_size, mode_width, mount.fov_h, mount.view_tilt, mount.lens_fov,
                                     mount.lens_center, mount.mount, mount.tilt, mount.roll)
    return _points(warp_mesh(reprojection, mount.mirror, mesh_w, mesh_h))


def clip_warp_mesh(
    src_size: tuple[int, int],
    out_size: tuple[int, int],
    mode_width: int,
    mount: MountConfig,
) -> tuple[list[dai.Point2f], int, int]:
    """The warp mesh for a raw clip (`clip_warp`), with its mesh size: a raw clip is the sensor through the mount and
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
    """The mesh of the one correction a camera uses, (mesh, mesh_w, mesh_h) for `setWarpMesh`: the keystone
    only for a non-zero `keystone` alone, else the warp; both set warns and takes the view tilt."""
    if mount.view_tilt != 0.0 and mount.keystone != 0.0:
        logger.warning("view tilt (%.1f) and keystone (%.2f) are both set; they are exclusive — using the view tilt",
                       mount.view_tilt, mount.keystone)
    if mount.view_tilt != 0.0 or mount.keystone == 0.0:
        _log_lens_reach(src_size, mode_width, mount)
        return find_warp(src_size, out_size, mode_width, mount), WARP_MESH, WARP_MESH

    src_w, src_h = src_size
    out_w, out_h = out_size
    if out_w == src_w:                                          # wide: output is the whole frame
        source_rect: tuple[float, float, float, float] = (0.0, 0.0, float(src_w), float(src_h))
        offset: float = src_w * 0.5 * mount.keystone
    else:                                                       # square: cut from the center
        side: int = out_h - 1                                   # one row less: no yellow line at the bottom
        source_rect = ((src_w - side) / 2, (src_h - side) / 2, float(side), float(side))
        offset = src_h * 0.5 * mount.keystone
    check_keystone(mount)
    upside_down: bool = round(mount.mount / 180.0) % 2 == 1      # both flips, and the mirror on top
    mesh = _points(keystone_mesh_points(source_rect, offset, mount.mirror != upside_down, upside_down,
                                        KEYSTONE_MESH_W, KEYSTONE_MESH_H))
    return mesh, KEYSTONE_MESH_W, KEYSTONE_MESH_H


def check_keystone(mount: MountConfig) -> None:
    """A keystone at a quarter-turn mount refuses: the keystone takes mount 0 or 180."""
    if mount.keystone != 0.0 and mount.view_tilt == 0.0 and round(mount.mount / 90.0) % 2:
        raise ValueError(f'the keystone takes mount 0 or 180, not {mount.mount}')


def _log_lens_reach(src_size: tuple[int, int], mode_width: int, mount: MountConfig) -> None:
    """The lens reach's report, a warning when the black edge is wider than `LENS_REACH_WARNING`."""
    report = lens_reach_report(src_size, mode_width, mount)
    if report is not None:
        message, pixels = report
        (logger.warning if pixels > LENS_REACH_WARNING else logger.info)(message)


def _points(points: list[tuple[float, float]]) -> list[dai.Point2f]:
    return [dai.Point2f(x, y) for x, y in points]
