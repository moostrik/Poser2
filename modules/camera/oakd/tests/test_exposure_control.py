"""The OAK-D's exposure control: every value goes out once at the open, the exposure region included, a change sends
its own, the values in use come back off a frame. Runs without a device, on a depthai 2 install."""

import unittest
from datetime import timedelta
from unittest.mock import MagicMock

import depthai as dai

from modules.camera.oak_device import AntiBanding
from modules.camera.oakd import OakExposureControl, OakExposureSettings
from modules.utils import Rect

EXPOSURE_VALUES: int = 5    # anti-banding, compensation, auto exposure, its lock, the region


class FakeQueue:
    def __init__(self) -> None:
        self.sent: list[dai.CameraControl] = []

    def send(self, msg: dai.CameraControl) -> None:
        self.sent.append(msg)


def a_frame() -> MagicMock:
    frame = MagicMock()
    frame.getExposureTime.return_value = timedelta(microseconds=8333)
    frame.getSensitivity.return_value = 400
    return frame


class OakExposureControlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.exposure = OakExposureSettings()
        self.queue = FakeQueue()
        self.control = OakExposureControl(self.exposure, self.queue, lambda x, y: (x * 1280.0, y * 800.0), (1280, 800))

    def tearDown(self) -> None:
        self.control.close()

    def test_every_value_goes_out_once_at_the_open(self) -> None:
        self.assertEqual(len(self.queue.sent), EXPOSURE_VALUES)

    def test_a_change_sends_its_value(self) -> None:
        self.exposure.auto_exposure = False                 # manual: the exposure goes out
        self.exposure.exposure = 2000
        self.exposure.exposure_compensation = 2
        self.exposure.exposure_region = Rect(0.0, 0.0, 0.5, 0.5)
        self.assertEqual(len(self.queue.sent), EXPOSURE_VALUES + 4)

    def test_after_closing_a_change_sends_nothing(self) -> None:
        self.control.close()
        self.exposure.exposure_compensation = 3
        self.assertEqual(len(self.queue.sent), EXPOSURE_VALUES)

    def test_the_values_in_use_come_back_off_a_frame_and_leave_the_settings(self) -> None:
        saved = self.exposure.to_dict()
        self.control.readback(a_frame())
        self.assertEqual((self.exposure.exposure_used, self.exposure.iso_used), (8333, 400))
        self.assertEqual(self.exposure.to_dict(), saved)        # a settings file sees no change

    def test_auto_switched_off_takes_over_the_values_in_use(self) -> None:
        self.control.readback(a_frame())
        self.exposure.auto_exposure = False
        self.assertEqual((self.exposure.exposure, self.exposure.iso), (8333, 400))

    def test_auto_switched_off_before_a_frame_keeps_the_settings(self) -> None:
        before = (self.exposure.exposure, self.exposure.iso)
        self.exposure.auto_exposure = False
        self.assertEqual((self.exposure.exposure, self.exposure.iso), before)

    def test_a_file_with_auto_anti_banding_gets_50_hz(self) -> None:
        with self.assertLogs('modules.settings', 'WARNING'):
            self.exposure.update_from_dict({'anti_banding': 'AUTO'})
        self.assertEqual(self.exposure.anti_banding, AntiBanding.MAINS_50_HZ)


if __name__ == '__main__':
    unittest.main()
