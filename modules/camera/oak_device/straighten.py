"""Straighten and the device warp's orientation, alike on both OAKs: the IMU's raw reading into the warp's calibration
(`WarpSettings`), and the tilt and roll a device warp undoes from it at each open."""

import logging
import math
from dataclasses import replace

from .. import RigCameraSettings
from ..geometry import MountConfig, calibrated_orientation

from .device_settings import WarpSettings
from .mount_readout import MountReadout

logger = logging.getLogger(__name__)


def device_warp_orientation(settings: RigCameraSettings, warp: WarpSettings | None, mount: MountConfig,
                            device_id: str) -> MountConfig:
    """The mount with the tilt and roll a device warp undoes, for this open: the calibration Straighten wrote in `warp`
    (0 and 0 without one), the roll less `roll_offset` and the rotation (`calibrated_orientation`), into the readings as
    what the straight image is corrected for. With `tilt_correction` off, `view_tilt` and roll 0, nothing corrected."""
    readings = settings.readings
    if not settings.tilt_correction:
        logger.info(f'{device_id} tilt correction off: warp at view tilt {mount.view_tilt:+.2f}, roll 0')
        readings.tilt_corrected = readings.roll_corrected = math.nan
        return replace(mount, tilt=mount.view_tilt, roll=0.0)
    calibrated: tuple[float, float] = (warp.tilt_calibrated, warp.roll_calibrated) if warp is not None else (0.0, 0.0)
    tilt, roll = calibrated_orientation(*calibrated, readings.roll_offset, mount.rotation)
    logger.info(f'{device_id} warp from its calibration: tilt {tilt:+.2f}, roll {roll:+.2f}')
    readings.tilt_corrected = tilt
    readings.roll_corrected = roll
    return replace(mount, tilt=tilt, roll=roll)


def calibrate(warp: WarpSettings, readout: MountReadout, device_id: str) -> bool:
    """Straighten: the IMU's raw reading, the roll before `roll_offset` and holding the rotation, into the calibration;
    False, warned of, without a reading."""
    tilt, roll = readout.tilt, readout.roll
    if math.isnan(tilt) or math.isnan(roll):
        logger.warning(f'{device_id} Straighten: no IMU reading, nothing calibrated')
        return False
    warp.tilt_calibrated = tilt
    warp.roll_calibrated = roll
    logger.info(f'{device_id} Straighten: calibrated at tilt {tilt:+.2f}, roll {roll:+.2f}; reopening')
    return True
