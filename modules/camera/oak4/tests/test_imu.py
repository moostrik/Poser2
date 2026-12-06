"""The OAK4's IMU: its zero offset off its readings, as on the OAK-D, the raw reading kept. Runs without a device, on a
depthai 3 install."""

import unittest
from types import SimpleNamespace

from modules.camera.geometry import unroll_imu_frame
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.imu import IMU_BOARD_ROLL
from modules.camera.oak4.settings import Oak4CameraSettings, Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings
from modules.camera.tests.test_imu_readout import gravity


class ZeroOffsetTest(unittest.TestCase):
    def test_the_readings_are_less_the_zero_offset(self) -> None:
        settings = Oak4CameraSettings()
        settings.initialize()
        settings.imu.zero_tilt, settings.imu.zero_roll = 1.0, -2.0
        camera = Camera(settings, device=Oak4DeviceSettings(device_id='A'), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        sample = unroll_imu_frame(gravity(11.0, 3.0), -IMU_BOARD_ROLL)
        camera._imu_callback('imu', SimpleNamespace(packets=[SimpleNamespace(acceleroMeter=SimpleNamespace(
            x=sample[0], y=sample[1], z=sample[2]))]))
        self.assertAlmostEqual(settings.imu.tilt_measured, 10.0, places=6)
        self.assertAlmostEqual(settings.imu.roll_measured, 5.0, places=6)
        self.assertAlmostEqual(camera.imu.raw[0], 11.0, places=6)


if __name__ == '__main__':
    unittest.main()
