"""An OAK frame's sensor reading: the exposure and ISO the frame was taken with, not the panel's. Runs without a
device, on depthai 2 or 3."""

import unittest
from datetime import timedelta
from unittest.mock import MagicMock

from modules.camera import SensorReading
from modules.camera.oak_device import sensor_reading


class SensorReadingTest(unittest.TestCase):
    def test_a_frame_carries_the_exposure_and_iso_it_was_taken_with(self) -> None:
        frame = MagicMock()
        frame.getExposureTime.return_value = timedelta(microseconds=8333)
        frame.getSensitivity.return_value = 1200
        self.assertEqual(sensor_reading(frame), SensorReading(8333, 1200))


if __name__ == '__main__':
    unittest.main()
