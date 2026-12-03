"""The OAKs' mount readout: the IMU's accelerometer samples into the camera's frame, smoothed into one gravity vector,
its tilt and roll into the readings."""

import math
from typing import Any, cast

from .. import RigCameraSettings
from ..geometry import orientation_from_gravity, imu_to_camera, unroll_imu_frame

from .device_settings import ImuAlignmentSettings

IMU_RATE_HZ: int = 5
IMU_SMOOTHING: float = 0.1      # how hard each sample pulls the average: the camera is on a tripod, a reading is mostly noise


def accelerometer_samples(msg: Any) -> list[tuple[float, float, float]]:
    """An IMU message's accelerometer samples (x, y, z), as both depthai versions hand them."""
    return [(p.acceleroMeter.x, p.acceleroMeter.y, p.acceleroMeter.z) for p in msg.packets]


class MountReadout:
    """The mount readout: the accelerometer's samples into the camera's frame and smoothed into one gravity vector,
    its tilt and its roll less the IMU's alignment into the readings. `board_roll` is the IMU's turn on the board (°);
    `alignment` the unit's IMU alignment, None for 0 and 0; `imu_rotation` the board's IMU-to-camera extrinsics, None
    where it has none."""

    def __init__(self, settings: RigCameraSettings, board_roll: float, alignment: ImuAlignmentSettings | None = None) -> None:
        self.settings: RigCameraSettings = settings
        self.board_roll: float = board_roll
        self.alignment: ImuAlignmentSettings | None = alignment
        self.imu_rotation: list[list[float]] | None = None
        self.gravity: tuple[float, float, float] | None = None
        self.tilt: float = math.nan     # the IMU's tilt and roll (°), before its alignment; NaN before the first sample
        self.roll: float = math.nan

    def update(self, samples: list[tuple[float, float, float]]) -> float | None:
        """The samples in, the readings set; the tilt (°), None before the first sample."""
        for sample in samples:
            vector: tuple[float, float, float] = unroll_imu_frame(imu_to_camera(sample, self.imu_rotation),
                                                                  self.board_roll)
            if self.gravity is None:
                self.gravity = vector
            else:
                self.gravity = cast(tuple[float, float, float], tuple(
                    previous + IMU_SMOOTHING * (current - previous)
                    for previous, current in zip(self.gravity, vector)
                ))
        if self.gravity is None:
            return None
        tilt, roll = orientation_from_gravity(*self.gravity)
        self.tilt, self.roll = tilt, roll
        alignment: ImuAlignmentSettings | None = self.alignment
        self.settings.readings.tilt_measured = tilt - (alignment.tilt if alignment is not None else 0.0)
        self.settings.readings.roll_measured = roll - (alignment.roll if alignment is not None else 0.0)
        return tilt
