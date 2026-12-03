"""The OAKs' mount readout: the accelerometer's samples smoothed into the readings' tilt and roll, the IMU's alignment
and the board's turn taken off. Runs without a device, on depthai 2 or 3."""

import math
import unittest
from types import SimpleNamespace

from modules.camera import RigCameraSettings
from modules.camera.geometry import unroll_imu_frame
from modules.camera.oak_device import ImuAlignmentSettings, MountReadout, accelerometer_samples
from modules.camera.oak_device.mount_readout import IMU_SMOOTHING


def gravity(tilt: float, roll: float) -> tuple[float, float, float]:
    """The gravity vector a camera at this tilt and roll would see, in its own frame: tilt about x, then roll about z,
    applied to the level reading (0, 1, 0)."""
    t, r = math.radians(tilt), math.radians(roll)
    x, y, z = 0.0, 1.0, 0.0
    y, z = y * math.cos(t), -y * math.sin(t)
    x, y = x * math.cos(r) + y * math.sin(r), y * math.cos(r) - x * math.sin(r)
    return (x, y, z)


class TestMountReadout(unittest.TestCase):
    def _settings(self) -> RigCameraSettings:
        settings = RigCameraSettings()
        settings.initialize()
        return settings

    def test_no_sample_sets_nothing(self) -> None:
        settings = self._settings()
        self.assertIsNone(MountReadout(settings, 0.0).update([]))
        self.assertTrue(math.isnan(settings.readings.tilt_measured))

    def test_the_first_sample_is_the_reading(self) -> None:
        settings = self._settings()
        tilt = MountReadout(settings, 0.0).update([gravity(10.0, 3.0)])
        assert tilt is not None
        self.assertAlmostEqual(tilt, 10.0, places=6)
        self.assertAlmostEqual(settings.readings.tilt_measured, 10.0, places=6)
        self.assertAlmostEqual(settings.readings.roll_measured, 3.0, places=6)

    def test_a_later_sample_pulls_the_average_by_the_smoothing(self) -> None:
        readout = MountReadout(self._settings(), 0.0)
        readout.update([(0.0, 1.0, 0.0)])
        readout.update([(1.0, 1.0, 0.0)])
        assert readout.gravity is not None
        self.assertAlmostEqual(readout.gravity[0], IMU_SMOOTHING, places=9)

    def test_the_alignment_and_the_board_roll_come_off_the_reading(self) -> None:
        settings = self._settings()
        readout = MountReadout(settings, 90.0, ImuAlignmentSettings(tilt=1.5, roll=2.0))
        readout.update([unroll_imu_frame(gravity(4.0, 5.0), -90.0)])
        self.assertAlmostEqual(settings.readings.tilt_measured, 2.5, places=6)
        self.assertAlmostEqual(settings.readings.roll_measured, 3.0, places=6)
        self.assertAlmostEqual((readout.tilt, readout.roll), (4.0, 5.0), places=6)     # the raw reading, for Straighten

    def test_an_imu_message_s_samples(self) -> None:
        packet = SimpleNamespace(acceleroMeter=SimpleNamespace(x=0.1, y=9.8, z=-0.2))
        self.assertEqual(accelerometer_samples(SimpleNamespace(packets=[packet, packet])), [(0.1, 9.8, -0.2)] * 2)


if __name__ == '__main__':
    unittest.main()
