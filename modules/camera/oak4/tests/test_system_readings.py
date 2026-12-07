"""The camera's own report of its load and its link reaches its device group, and leaves it when it closes; the
device's verdict on the link. Runs without a device. On a depthai 3 install (`.venv`)."""

import unittest
from types import SimpleNamespace
from typing import Any

import depthai as dai

from modules.camera import CameraSettings, ImuSettings
from modules.camera.oak4 import CameraLink, Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.device_readout import Oak4DeviceReadout
from modules.camera.oak4.device import link_name
from modules.utils import Verdict


class SystemReadingsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        message: Any = SimpleNamespace(cpuAvgUsage=SimpleNamespace(average=0.48), ddrMemoryUsage=SimpleNamespace(used=1, total=4),
                                       chipTemperature=SimpleNamespace(average=54.5))
        self.camera._system_callback('system', message)

    def test_the_report_fills_the_readings_in_percent_and_degrees(self) -> None:
        readings = self.camera.device_readout.settings
        self.assertAlmostEqual(readings.cpu, 48.0)
        self.assertAlmostEqual(readings.memory, 25.0)
        self.assertAlmostEqual(readings.temperature, 54.5)

    def test_a_closed_camera_reports_no_load(self) -> None:
        self.camera._close()
        readings = self.camera.device_readout.settings
        self.assertEqual((readings.cpu, readings.memory, readings.temperature), (0.0, 0.0, 0.0))

    def test_a_closed_camera_shows_no_link(self) -> None:
        self.camera.device_readout.open('USB')
        self.camera._close()
        self.assertEqual(self.camera.device_readout.settings.link_used, '')


class DeviceReadoutTest(unittest.TestCase):
    def verdict(self, link_used: str | None) -> tuple[Verdict, str]:
        """The verdict of a device asked for USB, opened on `link_used`; None, never opened."""
        readout = Oak4DeviceReadout(Oak4DeviceSettings(link=CameraLink.USB))
        if link_used is not None:
            readout.open(link_used)
        readout.update()
        self.assertEqual((readout.settings.health, readout.settings.reason), (readout.health, readout.reason))
        return readout.health, readout.reason

    def test_on_the_link_asked_for_it_is_green(self) -> None:
        self.assertEqual(self.verdict('USB'), (Verdict.GREEN, ''))

    def test_on_the_other_link_it_is_amber(self) -> None:
        self.assertEqual(self.verdict('ETHERNET'), (Verdict.AMBER, 'on ETHERNET, not USB'))

    def test_closed_it_is_gray(self) -> None:
        self.assertEqual(self.verdict(None), (Verdict.GREY, ''))


class LinkNameTest(unittest.TestCase):
    def test_the_two_routes_read_as_their_links(self) -> None:
        self.assertEqual(link_name(dai.XLinkProtocol.X_LINK_USB_EP), 'USB')
        self.assertEqual(link_name(dai.XLinkProtocol.X_LINK_TCP_IP), 'ETHERNET')

    def test_another_route_keeps_its_own_name(self) -> None:
        self.assertEqual(link_name(dai.XLinkProtocol.X_LINK_USB_VSC), 'X_LINK_USB_VSC')


if __name__ == '__main__':
    unittest.main()
