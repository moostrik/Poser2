"""ImuReadout: a camera's IMU, its tilt and roll into its group and its verdict on the mount."""

import math
from collections.abc import Callable
from typing import cast

from modules.utils import Verdict

from .geometry import TILT_STEP, correction_roll, imu_to_camera, orientation_from_gravity, unroll_imu_frame, wrapped_angle
from .settings import ImuSettings

IMU_SMOOTHING: float = 0.1      # how hard each sample pulls the average: the camera is on a tripod, a reading is mostly noise

NO_READING: tuple[float, float] = (math.nan, math.nan)


class ImuReadout:
    """The IMU's part of a camera: the accelerometer's samples into the camera's frame and smoothed into one gravity
    vector, or a recording's reading held; its raw tilt and roll (°), which Straighten takes, and those less the IMU's
    zero offset, the measured ones, which the frames, the correction and the mount check take and its group shows;
    each pair set as one tuple, NaN before the first reading. `board_roll` is the IMU's turn on the board (°);
    `zero_offset` reads the tilt and roll (°) the unit's IMU reads when the camera is level, None for 0 and 0;
    `imu_rotation` the board's IMU-to-camera extrinsics, None where it has none."""

    def __init__(self, settings: ImuSettings, board_roll: float = 0.0,
                 zero_offset: Callable[[], tuple[float, float]] | None = None) -> None:
        self.settings: ImuSettings = settings
        self.name: str = 'imu'
        self.board_roll: float = board_roll
        self._zero_offset: Callable[[], tuple[float, float]] | None = zero_offset
        self.imu_rotation: list[list[float]] | None = None
        self.gravity: tuple[float, float, float] | None = None
        self.raw: tuple[float, float] = NO_READING
        self.measured: tuple[float, float] = NO_READING
        self.deviation: tuple[float, float] = NO_READING   # the measured mount less the correction, at the last check
        self.health: Verdict = Verdict.GREEN
        self.reason: str = ''

    def update(self, samples: list[tuple[float, float, float]]) -> bool:
        """The accelerometer's samples (x, y, z) in, the readings set; False before the first sample."""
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
            return False
        tilt, roll = orientation_from_gravity(*self.gravity)
        self.raw = (tilt, roll)
        zero_tilt, zero_roll = self._zero_offset() if self._zero_offset is not None else (0.0, 0.0)
        self._set_measured((tilt - zero_tilt, roll - zero_roll))
        return True

    def hold(self, tilt: float, roll: float) -> None:
        """A recording's reading (°), recorded less its zero offset: the measured tilt and roll, no raw one."""
        self.raw = NO_READING
        self._set_measured((tilt, roll))

    def _set_measured(self, measured: tuple[float, float]) -> None:
        self.measured = measured
        self.settings.tilt_measured, self.settings.roll_measured = measured

    def check(self, rotation: float, tilt: float, roll: float) -> None:
        """The mount check against a correction for `tilt` and `roll` (°), the roll past `rotation`: the signed
        deviation of the measured mount, and the verdict, amber ("bumped") past `TILT_STEP`, green without a reading
        or a correction; into the group."""
        measured_tilt, measured_roll = self.measured
        roll_off: float = (math.nan if math.isnan(measured_roll) or math.isnan(roll)
                           else wrapped_angle(correction_roll(measured_roll, rotation) - roll))
        self.deviation = (measured_tilt - tilt, roll_off)
        if any(abs(value) > TILT_STEP for value in self.deviation):     # NaN is off nothing
            self.health = Verdict.AMBER
            self.reason = f'bumped, {self.deviation[0]:+.2f}° tilt, {self.deviation[1]:+.2f}° roll off its correction'
        else:
            self.health, self.reason = Verdict.GREEN, ''
        self.settings.health = self.health

    def uncorrected(self) -> None:
        """The mount check without a correction: nothing to be off."""
        self.check(0.0, math.nan, math.nan)
