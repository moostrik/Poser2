"""How a rig camera is mounted and what its lens is, and what its open log says of both."""

import math
from dataclasses import dataclass

from ..settings import Projection
from .warp import coverage_summary, frame_coverage, warp_reprojection, warp_window
from .frame_window import FrameWindow
from .reprojection import Reprojection


@dataclass
class MountConfig:
    """How a camera is mounted and what its lens is, as the warp and the correction need it."""
    rotation: float             # ° the camera is turned about its lens axis: 0, 90, 180 or 270
    mirror: bool                # the straight image mirrored left to right, last
    fov: float                # ° a CYLINDRICAL frame spans, quoted for the un-cropped sensor width
    projection: Projection = Projection.CYLINDRICAL
    view_tilt: float = 0.0      # ° a CYLINDRICAL frame looks up, sizing it
    tilt: float = 0.0           # ° the camera is aimed up, the IMU's, which the warp undoes
    roll: float = 0.0           # ° the camera is turned about its lens axis past the rotation, which the warp undoes
    lens: tuple[float, float, float] | None = None  # the unit's lens (focal px/rad, cx, cy) at the sensor mode; None,
                                                    # the nominal one from `fov` (`source_lens`), and a PERSPECTIVE
                                                    # frame handed on as it is


def warp_reprojection_of(src_size: tuple[int, int], out_size: tuple[int, int], mode_width: int,
                         mount: MountConfig) -> Reprojection:
    """The warp's reprojection for this mount, on the device as its mesh or on the PC."""
    return warp_reprojection(src_size, out_size, mode_width, mount.fov, mount.view_tilt, mount.lens, mount.rotation,
                             mount.tilt, mount.roll, mount.projection)


def frame_summary(src_size: tuple[int, int], out_size: tuple[int, int], mount: MountConfig) -> str:
    """One line for the open log: the window the warp delivers (`warp_window`), the tilt and roll it undoes and the
    rows the sensor covers."""
    reprojection = warp_reprojection_of(src_size, out_size, src_size[0], mount)
    window: FrameWindow = warp_window(src_size, out_size, src_size[0], mount.fov, mount.view_tilt, mount.lens,
                                      mount.rotation, mount.tilt, mount.projection)
    coverage = frame_coverage(reprojection, src_size, mount.mirror)
    return (f'frame {out_size[0]}x{out_size[1]} {mount.projection.name.lower()}: elevation {window.elevation_bottom:+.1f} to '
            f'{window.elevation_top:+.1f} deg, horizon at row {window.horizon_px:.1f}, {window.focal:.1f} px/rad; '
            f'tilt {mount.tilt:+.2f} and roll {mount.roll:+.2f} deg undone; '
            f'{coverage_summary(coverage, reprojection, mount.mirror)}')


def missing_lens_report(mount: MountConfig) -> str | None:
    """One line for the open log where a PERSPECTIVE frame has no factory lens to straighten it by; None otherwise."""
    if mount.projection != Projection.PERSPECTIVE or (mount.lens is not None and mount.lens[0] > 0.0):
        return None
    return 'no factory lens: the PERSPECTIVE frame is handed on as it is, not straightened'


def lens_reach_report(src_size: tuple[int, int], mode_width: int, mount: MountConfig) -> tuple[str, float] | None:
    """Where the unit's lens reaches less than half of `fov` on a side of its center, so a CYLINDRICAL strip's edge
    columns near the horizon go black: one line for the open log and the black width (px); None when it reaches, the
    lens is the nominal one or the frame is PERSPECTIVE."""
    if mount.lens is None or mount.projection != Projection.CYLINDRICAL:
        return None
    focal, cx, _ = mount.lens
    if focal <= 0.0:
        return None
    left: float = math.degrees(cx / focal)
    right: float = math.degrees((src_size[0] - 1 - cx) / focal)
    shortfall: float = mount.fov / 2.0 - min(left, right)
    if shortfall <= 0.0:
        return None
    pixels: float = math.radians(shortfall) * mode_width / math.radians(mount.fov)
    message: str = (f"fov {mount.fov:.1f} exceeds the lens reach ({left:.2f} deg left, {right:.2f} deg right "
                    f"of its center): about {pixels:.1f} px black at the {'left' if left < right else 'right'} "
                    f"edge near the horizon")
    return message, pixels
