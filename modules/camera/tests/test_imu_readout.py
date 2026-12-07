"""A camera's IMU readout: the accelerometer's samples smoothed into the IMU group's tilt and roll, the zero offset and
the board's turn taken off, a recording's reading held, and the mount check against the correction."""

import math
import unittest

from modules.camera import ImuReadout, ImuSettings
from modules.camera.geometry import TILT_STEP, unroll_imu_frame
from modules.camera.imu_readout import IMU_SMOOTHING
from modules.utils import Verdict


def gravity(tilt: float, roll: float) -> tuple[float, float, float]:
    """The gravity vector a camera at this tilt and roll would see, in its own frame: tilt about x, then roll about z,
    applied to the level reading (0, 1, 0)."""
    t, r = math.radians(tilt), math.radians(roll)
    x, y, z = 0.0, 1.0, 0.0
    y, z = y * math.cos(t), -y * math.sin(t)
    x, y = x * math.cos(r) + y * math.sin(r), y * math.cos(r) - x * math.sin(r)
    return (x, y, z)


def imu() -> ImuSettings:
    settings = ImuSettings()
    settings.initialize()
    return settings


class TestImuReadout(unittest.TestCase):
    def test_no_sample_sets_nothing(self) -> None:
        settings = imu()
        self.assertFalse(ImuReadout(settings).update([]))
        self.assertTrue(math.isnan(settings.tilt_measured))

    def test_the_first_sample_is_the_reading(self) -> None:
        settings = imu()
        readout = ImuReadout(settings)
        self.assertTrue(readout.update([gravity(10.0, 3.0)]))
        self.assertAlmostEqual(readout.measured[0], 10.0, places=6)
        self.assertAlmostEqual(settings.tilt_measured, 10.0, places=6)
        self.assertAlmostEqual(settings.roll_measured, 3.0, places=6)

    def test_a_later_sample_pulls_the_average_by_the_smoothing(self) -> None:
        readout = ImuReadout(imu())
        readout.update([(0.0, 1.0, 0.0)])
        readout.update([(1.0, 1.0, 0.0)])
        assert readout.gravity is not None
        self.assertAlmostEqual(readout.gravity[0], IMU_SMOOTHING, places=9)

    def test_the_zero_offset_and_the_board_roll_come_off_the_reading(self) -> None:
        settings = imu()
        readout = ImuReadout(settings, 90.0)
        readout.update([unroll_imu_frame(gravity(4.0, 5.0), -90.0)], (1.5, 2.0))
        self.assertAlmostEqual(settings.tilt_measured, 2.5, places=6)
        self.assertAlmostEqual(settings.roll_measured, 3.0, places=6)
        self.assertAlmostEqual(readout.raw[0], 4.0, places=6)      # the raw reading, for Straighten
        self.assertAlmostEqual(readout.raw[1], 5.0, places=6)

    def test_the_measured_pair_is_one_side(self) -> None:
        """The tilt and roll the correction takes are both less the zero offset, never one raw and one not."""
        readout = ImuReadout(imu(), 0.0)
        readout.update([gravity(11.0, 3.0)], (1.0, -2.0))
        tilt, roll = readout.measured
        self.assertAlmostEqual(tilt, 10.0, places=6)
        self.assertAlmostEqual(roll, 5.0, places=6)

    def test_a_recording_s_reading_is_held_as_measured(self) -> None:
        settings = imu()
        readout = ImuReadout(settings)
        readout.hold(12.0, -1.0)
        self.assertEqual((settings.tilt_measured, settings.roll_measured), (12.0, -1.0))
        self.assertTrue(math.isnan(readout.raw[0]))

    def test_the_mount_check(self) -> None:
        settings = imu()
        readout = ImuReadout(settings)
        readout.hold(10.2, -1.2)
        readout.check(0, 10.0, -1.0)
        self.assertAlmostEqual(readout.deviation[0], 0.2)
        self.assertAlmostEqual(readout.deviation[1], -0.2)
        self.assertEqual(settings.health, Verdict.GREEN)
        readout.check(0, 10.2 - 2 * TILT_STEP, -1.2)
        self.assertEqual(settings.health, Verdict.AMBER)
        self.assertIn('bumped', readout.reason)
        self.assertEqual(settings.reason, readout.reason)
        readout.check(0, 10.2, -1.2)
        self.assertEqual(settings.reason, '')

    def test_the_roll_holds_the_rotation(self) -> None:
        readout = ImuReadout(imu())
        readout.hold(12.0, -179.0)
        readout.check(180, 12.0, 1.0)
        self.assertAlmostEqual(readout.deviation[1], 0.0)

    def test_green_without_a_reading_or_a_correction(self) -> None:
        settings = imu()
        readout = ImuReadout(settings)
        readout.check(0, 10.0, 0.0)
        self.assertEqual(settings.health, Verdict.GREEN)
        readout.hold(13.0, 0.5)
        readout.uncorrected()
        self.assertEqual(settings.health, Verdict.GREEN)
        self.assertTrue(math.isnan(readout.deviation[0]))


if __name__ == '__main__':
    unittest.main()
