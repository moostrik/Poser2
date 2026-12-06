"""An OAK-D's own report of its load and its USB speed reach its device group, and leave it when it closes, as its video's
rate and latency do. Runs without a device, on a depthai 2 install (`.venv-oakd`)."""

import math
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import depthai as dai

from modules.camera import CameraSettings, ImuSettings, Projection
from modules.camera.oakd import Camera, OakDeviceSettings, OakReprojectionSettings, OakSensorSettings


class SystemReadingsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = Camera(CameraSettings(), detector=MagicMock(), projection=Projection.CYLINDRICAL, fov=127.0, device=OakDeviceSettings(), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=OakReprojectionSettings())
        message: Any = SimpleNamespace(leonCssCpuUsage=SimpleNamespace(average=0.40),
                                       leonMssCpuUsage=SimpleNamespace(average=0.20),
                                       ddrMemoryUsage=SimpleNamespace(used=1, total=4),
                                       chipTemperature=SimpleNamespace(average=48.5))
        self.camera._system_callback(message)

    def test_the_report_fills_the_readings_in_percent_and_degrees(self) -> None:
        readings = self.camera.device_settings
        self.assertAlmostEqual(readings.cpu, 30.0)          # the two Leon CPUs' average
        self.assertAlmostEqual(readings.memory, 25.0)
        self.assertAlmostEqual(readings.temperature, 48.5)

    def test_the_link_is_the_usb_speed(self) -> None:
        device = MagicMock()
        device.getUsbSpeed.return_value = dai.UsbSpeed.SUPER
        self.camera.device = device
        self.camera._read_link()
        self.assertEqual(self.camera.device_settings.link_used, 'USB SUPER')

    def test_a_closed_camera_reports_no_load_and_no_link(self) -> None:
        self.camera.device_settings.link_used = 'USB SUPER'
        self.camera._close()
        readings = self.camera.device_settings
        self.assertEqual((readings.cpu, readings.memory, readings.temperature, readings.link_used), (0.0, 0.0, 0.0, ''))

    def test_a_closed_camera_reads_no_rate(self) -> None:
        sensor = self.camera.sensor
        sensor.fps, sensor.latency = 60.0, 30.0
        self.camera._close()
        self.assertEqual(sensor.fps, 0.0)
        self.assertTrue(math.isnan(sensor.latency))


if __name__ == '__main__':
    unittest.main()
