"""An OAK frame's readings: the IMU's tilt and roll as given, and the exposure and ISO the frame was taken with, not the
panel's. Runs without a device, on depthai 2 or 3."""

import unittest
from datetime import timedelta
from unittest.mock import MagicMock

from modules.camera import FrameReadings
from modules.camera.oak_device import frame_readings


class FrameReadingsTest(unittest.TestCase):
    def test_a_frame_carries_the_exposure_and_iso_it_was_taken_with(self) -> None:
        frame = MagicMock()
        frame.getExposureTime.return_value = timedelta(microseconds=8333)
        frame.getSensitivity.return_value = 1200
        self.assertEqual(frame_readings(frame, 2.5, -1.0), FrameReadings(2.5, -1.0, 8333, 1200))


if __name__ == '__main__':
    unittest.main()
