"""Straighten and the device warp's orientation, alike on both OAKs: the IMU's raw reading into the warp's calibration
(`WarpSettings`), and the tilt and roll a device warp undoes from it at each open."""

import logging
import math
from dataclasses import replace

from .. import RigCameraSettings
from ..geometry import MountConfig, calibrated_orientation

from .device_settings import ImuAlignmentSettings, WarpSettings
from .mount_readout import MountReadout

logger = logging.getLogger(__name__)


def device_warp_orientation(settings: RigCameraSettings, warp: WarpSettings | None,
                            alignment: ImuAlignmentSettings | None, mount: MountConfig, device_id: str) -> MountConfig:
    """The mount with the tilt and roll a device warp undoes, for this open: the calibration Straighten wrote in `warp`
    (0 and 0 without one) less the IMU's `alignment` (0 and 0 without one), the roll less the rotation too
    (`calibrated_orientation`). With `tilt_correction` off, `view_tilt` and roll 0, which correct for nothing."""
    if not settings.tilt_correction:
        logger.info(f'{device_id} tilt correction off: warp at view tilt {mount.view_tilt:+.2f}, roll 0')
        return replace(mount, tilt=mount.view_tilt, roll=0.0)
    calibrated: tuple[float, float] = (warp.tilt_calibrated, warp.roll_calibrated) if warp is not None else (0.0, 0.0)
    aligned: tuple[float, float] = (alignment.tilt, alignment.roll) if alignment is not None else (0.0, 0.0)
    tilt, roll = calibrated_orientation(*calibrated, *aligned, mount.rotation)
    logger.info(f'{device_id} warp from its calibration: tilt {tilt:+.2f}, roll {roll:+.2f}')
    return replace(mount, tilt=tilt, roll=roll)


def calibrate(warp: WarpSettings, readout: MountReadout, device_id: str) -> bool:
    """Straighten: the IMU's raw reading, before its alignment and holding the rotation, into the calibration;
    False, warned of, without a reading."""
    tilt, roll = readout.tilt, readout.roll
    if math.isnan(tilt) or math.isnan(roll):
        logger.warning(f'{device_id} Straighten: no IMU reading, nothing calibrated')
        return False
    warp.tilt_calibrated = tilt
    warp.roll_calibrated = roll
    logger.info(f'{device_id} Straighten: calibrated at tilt {tilt:+.2f}, roll {roll:+.2f}; reopening')
    return True
