"""An OAK-D's frame carries its readings: the IMU's latest tilt and roll and the frame's own exposure and ISO. Runs
without a device, on a depthai 2 install (`.venv-oakd`)."""

import math
import unittest
from datetime import timedelta
from unittest.mock import MagicMock

import numpy as np

from modules.camera import CameraFrame, CameraSettings, FrameReadings, ImuSettings, Projection
from modules.camera.oakd import Camera, OakDeviceSettings, OakReprojectionSettings, OakSensorSettings
from modules.camera.oak_device.capture_clock import clock_now

IMAGE: np.ndarray = np.zeros((4, 6), np.uint8)


def message(exposure_us: int, iso: int) -> MagicMock:
    msg = MagicMock()
    msg.getTimestamp.return_value = clock_now()
    msg.getExposureTime.return_value = timedelta(microseconds=exposure_us)
    msg.getSensitivity.return_value = iso
    msg.getCvFrame.return_value = IMAGE
    return msg


class FrameReadingsTest(unittest.TestCase):
    def setUp(self) -> None:
        settings = CameraSettings()
        settings.initialize()
        self.camera = Camera(settings, detector=MagicMock(), projection=Projection.CYLINDRICAL, fov=127.0, device=OakDeviceSettings(), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=OakReprojectionSettings())
        self.frames: list[CameraFrame] = []
        self.camera.add_frame_callback(self.frames.append)
        self.camera.running = True                          # as an open camera is

    def test_a_frame_carries_the_imu_s_reading_and_its_exposure(self) -> None:
        self.camera.imu.hold(15.5, -1.25)
        self.camera._video_callback(message(8000, 400))
        self.assertEqual(self.frames[0].readings, FrameReadings(15.5, -1.25, 8000, 400))

    def test_before_an_imu_sample_the_tilt_and_roll_are_nan(self) -> None:
        self.camera._video_callback(message(1000, 100))
        readings = self.frames[0].readings
        assert readings is not None
        self.assertTrue(math.isnan(readings.tilt) and math.isnan(readings.roll))
        self.assertEqual((readings.exposure, readings.iso), (1000, 100))


if __name__ == '__main__':
    unittest.main()
