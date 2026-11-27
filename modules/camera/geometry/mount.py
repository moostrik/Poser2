"""How a rig camera is mounted and what its lens is, and what its open log says of both."""

import math
from dataclasses import dataclass

from ..settings import Projection, RigCameraReadings
from .lens import lens_deviation, lens_field, source_lens
from .warp import coverage_summary, frame_coverage, warp_reprojection
from .frame_window import frame_window
from .reprojection import Reprojection, mounted_sensor


@dataclass
class MountConfig:
    """How a camera is mounted and what its lens is, as the warp and the correction need it."""
    mount: float                # ° the camera is turned about its lens axis: 0, 90, 180 or 270
    mirror: bool                # the straight image mirrored left to right, last
    fov_h: float                # ° the delivered frame spans, quoted for the un-cropped sensor width
    projection: Projection = Projection.CYLINDRICAL
    view_tilt: float = 0.0      # ° the virtual camera looks up, sizing the frame
    tilt: float = 0.0           # ° the camera is aimed up, the IMU's, which the warp undoes
    roll: float = 0.0           # ° the camera is turned about its lens axis past the mount, which the warp undoes
    lens_fov: float = 0.0       # the lens (`source_lens`); 0 takes `fov_h`
    lens_center_x: float = 0.0
    lens_center_y: float = 0.0

    @property
    def lens_center(self) -> tuple[float, float]:
        return (self.lens_center_x, self.lens_center_y)


def warp_reprojection_of(src_size: tuple[int, int], out_size: tuple[int, int], mode_width: int,
                         mount: MountConfig) -> Reprojection:
    """The warp's reprojection for this mount, on the device as its mesh or on the PC (HOST)."""
    return warp_reprojection(src_size, out_size, mode_width, mount.fov_h, mount.view_tilt, mount.lens_fov,
                             mount.lens_center, mount.mount, mount.tilt, mount.roll, mount.projection)


def frame_summary(src_size: tuple[int, int], out_size: tuple[int, int], mount: MountConfig) -> str:
    """One line for the open log: the window the warp delivers at the mount's view tilt, the tilt and roll it undoes
    and the rows the sensor covers."""
    reprojection = warp_reprojection_of(src_size, out_size, src_size[0], mount)
    sensor, center = mounted_sensor(src_size, mount.lens_center, mount.mount)
    window = frame_window(sensor, out_size, src_size[0], mount.fov_h, mount.view_tilt, mount.lens_fov, center)
    coverage = frame_coverage(reprojection, src_size, mount.mirror)
    return (f'frame {out_size[0]}x{out_size[1]} {mount.projection.name.lower()}: elevation {window.elevation_bottom:+.1f} to '
            f'{window.elevation_top:+.1f} deg, horizon at row {window.horizon_px:.1f}, {window.focal:.1f} px/rad; '
            f'tilt {mount.tilt:+.2f} and roll {mount.roll:+.2f} deg undone; '
            f'{coverage_summary(coverage, reprojection, mount.mirror)}')


def lens_report(readings: RigCameraReadings, lens: tuple[float, float, float], src_size: tuple[int, int],
                mount: MountConfig) -> str:
    """A unit's own lens, (focal px/rad, cx, cy) at `src_size`, against the shared one: its field and its largest
    bearing error into the readings (`fov_factory`, `lens_error`), and one line for the open log."""
    focal, cx, cy = lens
    field: float = lens_field(focal, src_size[0])
    error: float = lens_deviation(focal, cx, cy, src_size, src_size[0], mount.fov_h, mount.lens_fov, mount.lens_center)
    readings.fov_factory = field
    readings.lens_error = error
    return (f'lens: field {field:.1f} deg across {src_size[0]} px, center offset '
            f'({cx - (src_size[0] - 1) / 2.0:+.1f}, {cy - (src_size[1] - 1) / 2.0:+.1f}) px; '
            f'{error:.2f} deg off the shared lens')


def lens_reach_report(src_size: tuple[int, int], mode_width: int, mount: MountConfig) -> tuple[str, float] | None:
    """Where the lens reaches less than half of `fov_h` on a side of its center, so the edge columns near the
    horizon go black: one line for the open log and the black width (px); None when it reaches."""
    if mount.lens_fov <= 0.0:
        return None
    focal, cx, _ = source_lens(src_size, mode_width, mount.fov_h, mount.lens_fov, mount.lens_center)
    if focal <= 0.0:
        return None
    left: float = math.degrees(cx / focal)
    right: float = math.degrees((src_size[0] - 1 - cx) / focal)
    shortfall: float = mount.fov_h / 2.0 - min(left, right)
    if shortfall <= 0.0:
        return None
    pixels: float = math.radians(shortfall) * mode_width / math.radians(mount.fov_h)
    message: str = (f"fov {mount.fov_h:.1f} exceeds the lens reach ({left:.2f} deg left, {right:.2f} deg right "
                    f"of its center): about {pixels:.1f} px black at the {'left' if left < right else 'right'} "
                    f"edge near the horizon")
    return message, pixels
