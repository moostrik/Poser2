"""Straighten and the device warp's orientation, alike on both OAKs: the IMU's raw reading into the calibration, and
the tilt and roll a device warp undoes from it at each open."""

import logging
import math
from dataclasses import replace

from .. import RigCameraSettings
from ..geometry import MountConfig, calibrated_orientation

from .mount_readout import MountReadout

logger = logging.getLogger(__name__)


def device_warp_orientation(settings: RigCameraSettings, mount: MountConfig, device_id: str) -> MountConfig:
    """The mount with the tilt and roll a device warp undoes, for this open: the calibration Straighten wrote, the roll
    less `roll_offset` and the mount (`calibrated_orientation`), into the readings as what the straight image is
    corrected for. With `tilt_correction` off, `view_tilt` and roll 0, nothing corrected."""
    readings = settings.readings
    if not settings.tilt_correction:
        logger.info(f'{device_id} tilt correction off: warp at view tilt {mount.view_tilt:+.2f}, roll 0')
        readings.tilt_corrected = readings.roll_corrected = math.nan
        return replace(mount, tilt=mount.view_tilt, roll=0.0)
    tilt, roll = calibrated_orientation(settings.tilt_calibrated, settings.roll_calibrated, readings.roll_offset,
                                        mount.mount)
    logger.info(f'{device_id} warp from its calibration: tilt {tilt:+.2f}, roll {roll:+.2f}')
    readings.tilt_corrected = tilt
    readings.roll_corrected = roll
    return replace(mount, tilt=tilt, roll=roll)


def calibrate(settings: RigCameraSettings, readout: MountReadout, device_id: str) -> bool:
    """Straighten: the IMU's raw reading, the roll before `roll_offset` and holding the mount, into the calibration;
    False, warned of, without a reading."""
    tilt, roll = readout.tilt, readout.roll
    if math.isnan(tilt) or math.isnan(roll):
        logger.warning(f'{device_id} Straighten: no IMU reading, nothing calibrated')
        return False
    settings.tilt_calibrated = tilt
    settings.roll_calibrated = roll
    logger.info(f'{device_id} Straighten: calibrated at tilt {tilt:+.2f}, roll {roll:+.2f}; reopening')
    return True
