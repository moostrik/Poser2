"""An OAK-D's own report of its load and its USB speed reach the readings, and leave them when it closes. Runs
without a device, on a depthai 2 install (`.venv-oakd`)."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import depthai as dai

from modules.camera.oakd import Camera, OakCameraSettings


class SystemReadingsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = Camera(OakCameraSettings(), detector=MagicMock())
        message: Any = SimpleNamespace(leonCssCpuUsage=SimpleNamespace(average=0.40),
                                       leonMssCpuUsage=SimpleNamespace(average=0.20),
                                       ddrMemoryUsage=SimpleNamespace(used=1, total=4),
                                       chipTemperature=SimpleNamespace(average=48.5))
        self.camera._system_callback(message)

    def test_the_report_fills_the_readings_in_percent_and_degrees(self) -> None:
        readings = self.camera.settings.readings
        self.assertAlmostEqual(readings.cpu, 30.0)          # the two Leon CPUs' average
        self.assertAlmostEqual(readings.memory, 25.0)
        self.assertAlmostEqual(readings.temperature, 48.5)

    def test_the_link_is_the_usb_speed(self) -> None:
        device = MagicMock()
        device.getUsbSpeed.return_value = dai.UsbSpeed.SUPER
        self.camera.device = device
        self.camera._read_link()
        self.assertEqual(self.camera.settings.readings.link, 'USB SUPER')

    def test_a_closed_camera_reports_no_load_and_no_link(self) -> None:
        self.camera.settings.readings.link = 'USB SUPER'
        self.camera._close()
        readings = self.camera.settings.readings
        self.assertEqual((readings.cpu, readings.memory, readings.temperature, readings.link), (0.0, 0.0, 0.0, ''))


if __name__ == '__main__':
    unittest.main()
