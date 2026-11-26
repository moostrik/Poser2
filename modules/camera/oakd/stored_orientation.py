"""The OAK-D's last IMU reading, kept per device in a small file, so the next open builds its warp from it."""

import json
import logging
import math
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

ORIENTATION_FOLDER: str = 'data/cameras'


@dataclass(frozen=True)
class StoredOrientation:
    """An IMU's tilt and roll (°) as the mount readout measured them: the roll before `roll_offset`, holding the
    mount."""
    tilt: float
    roll: float


def orientation_path(device_id: str, folder: str = ORIENTATION_FOLDER) -> str:
    return os.path.join(folder, f'{device_id}.json')


def load_orientation(device_id: str, folder: str = ORIENTATION_FOLDER) -> StoredOrientation | None:
    """The reading stored for the device; None when there is none or it cannot be read (logged)."""
    path: str = orientation_path(device_id, folder)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding='utf-8') as file:
            data = json.load(file)
        orientation = StoredOrientation(float(data['tilt']), float(data['roll']))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning(f'{device_id}: the stored IMU reading {path} cannot be read ({exc}); taken as none')
        return None
    if math.isnan(orientation.tilt) or math.isnan(orientation.roll):
        return None
    return orientation


def save_orientation(device_id: str, orientation: StoredOrientation, folder: str = ORIENTATION_FOLDER) -> None:
    """The reading stored for the device, replacing the last; a failure is logged."""
    path: str = orientation_path(device_id, folder)
    try:
        os.makedirs(folder, exist_ok=True)
        with open(path + '.tmp', 'w', encoding='utf-8') as file:
            json.dump({'tilt': orientation.tilt, 'roll': orientation.roll}, file)
        os.replace(path + '.tmp', path)
    except OSError as exc:
        logger.warning(f'{device_id}: the IMU reading is not stored in {path} ({exc})')
