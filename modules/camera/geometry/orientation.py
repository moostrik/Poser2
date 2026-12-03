"""The camera's orientation from its IMU: the gravity vector into the camera's frame, and its tilt and roll."""

import logging
import math
from typing import cast

logger = logging.getLogger(__name__)

_malformed_warned: bool = False # a malformed IMU-to-camera matrix is logged once per run


def correction_roll(roll: float, rotation: float) -> float:
    """The roll (°) a correction undoes: a roll reading, which holds the rotation, less the rotation, wrapped to ±180;
    0 for NaN."""
    if math.isnan(roll):
        return 0.0
    return wrapped_angle(roll - rotation)


def calibrated_orientation(tilt: float, roll: float, alignment_tilt: float, alignment_roll: float,
                           rotation: float) -> tuple[float, float]:
    """The tilt and roll (°) a device warp undoes from its calibration, the IMU's raw reading at Straighten: the tilt
    less the IMU's alignment, the roll less the alignment and the rotation (`correction_roll`)."""
    return tilt - alignment_tilt, correction_roll(roll - alignment_roll, rotation)


def wrapped_angle(angle: float) -> float:
    """An angle (°) wrapped to [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def orientation_from_gravity(gx: float, gy: float, gz: float) -> tuple[float, float]:
    """Tilt and roll (°) from the gravity vector in the camera's frame (x right, y down, z forward); tilt
    positive aimed up, roll positive toward +x, NaN for a vector without length."""
    magnitude: float = math.sqrt(gx * gx + gy * gy + gz * gz)
    if magnitude < 1e-6:
        return (float('nan'), float('nan'))
    tilt: float = math.degrees(math.atan2(-gz, math.hypot(gx, gy)))
    roll: float = math.degrees(math.atan2(gx, gy))
    return (tilt, roll)


def imu_to_camera(vector: tuple[float, float, float],
                  extrinsics: list[list[float]] | None) -> tuple[float, float, float]:
    """A vector from the IMU's frame into the camera's, by the rotation of the 4x4 `extrinsics`; the vector as
    it is without them, or with a matrix that is not one (logged once)."""
    global _malformed_warned
    if not extrinsics:
        return vector
    try:
        return cast(tuple[float, float, float], tuple(
            sum(extrinsics[row][col] * vector[col] for col in range(3))
            for row in range(3)
        ))
    except (IndexError, TypeError) as exc:
        if not _malformed_warned:
            _malformed_warned = True
            logger.warning(f'IMU-to-camera extrinsics {extrinsics!r} are no 3x3 rotation ({exc}): the IMU frame is '
                           f'taken as the camera\'s (logged once)')
        return vector


def unroll_imu_frame(vector: tuple[float, float, float], board_roll: float) -> tuple[float, float, float]:
    """The vector with the IMU's mounting turn about the optical axis, `board_roll` (°), undone."""
    angle: float = math.radians(board_roll)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    x, y, z = vector
    return (x * cos_a - y * sin_a, x * sin_a + y * cos_a, z)
