"""Tests for the webcam backend against a fake OpenCV capture (no device)."""

import time
import unittest
from unittest import mock

import cv2
import numpy as np

from modules.camera import CameraFrame
from modules.camera.webcam import Camera, WebcamCameraSettings
from modules.utils import Verdict
from modules.camera.webcam.camera import ASKED_FPS


class FakeCapture:
    """A capture that delivers one frame per read, 4 high and 6 wide, with a band across the top."""

    def __init__(self, opens: bool = True) -> None:
        self.opens = opens
        self.released = False
        self.reads = 0
        self.raise_at: int = 0          # the read that raises, 0 for none
        self.asked: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self.opens

    def set(self, prop: int, value: float) -> bool:
        self.asked[prop] = value
        return True

    def read(self):
        self.reads += 1
        if self.reads == self.raise_at:
            raise RuntimeError('driver')
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        image[0] = 255
        time.sleep(0.005)
        return True, image

    def release(self) -> None:
        self.released = True


def wait_for(condition, timeout: float = 2.0) -> bool:
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


class TestWebCamera(unittest.TestCase):
    def setUp(self):
        self.settings = WebcamCameraSettings()
        self.settings.initialize()
        self.capture = FakeCapture()
        patcher = mock.patch('modules.camera.webcam.camera.cv2.VideoCapture', lambda index: self.capture)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.frames: list[CameraFrame] = []
        self.camera: Camera | None = None

    def tearDown(self):
        if self.camera is not None:
            self.camera.stop()
            self.camera.join()

    def test_delivers_frames_with_their_time_and_rate(self):
        self.camera = Camera(self.settings)
        self.camera.add_frame_callback(self.frames.append)
        before = time.perf_counter()
        self.camera.start()
        self.assertTrue(self.camera.connected)
        self.assertTrue(wait_for(lambda: len(self.frames) > 3))
        frame = self.frames[0]
        self.assertEqual(frame.cam_id, 0)
        self.assertEqual(frame.image.shape, (4, 6, 3))
        self.assertGreaterEqual(frame.timestamp, before)
        self.camera.update(time.perf_counter())
        self.assertGreater(self.settings.sensor.fps, 0.0)
        self.assertTrue(self.settings.running)
        self.assertEqual(self.camera.status().parts, {'video': Verdict.GREY})     # no requested rate
        self.assertEqual(self.camera.status().verdict, Verdict.GREEN)

    def test_the_frame_carries_its_rotation_and_mirror(self):
        settings = WebcamCameraSettings(rotation=270, mirror=True)
        settings.initialize()
        self.camera = Camera(settings)
        self.camera.add_frame_callback(self.frames.append)
        self.camera.start()
        self.assertTrue(wait_for(lambda: bool(self.frames)))
        frame = self.frames[0]
        self.assertEqual(frame.image.shape, (4, 6, 3))      # as delivered: the band still across the top
        self.assertEqual(int(frame.image[0, 0, 0]), 255)
        reprojection = frame.reprojection
        assert reprojection is not None
        self.assertEqual((reprojection.rotation, reprojection.size), (270, (4, 6)))
        self.assertTrue(frame.mirror)
        self.assertFalse(frame.straightened)

    def test_it_asks_the_driver_for_its_highest_rate(self):
        self.camera = Camera(self.settings)
        self.camera.start()
        self.assertEqual(self.capture.asked, {cv2.CAP_PROP_FPS: ASKED_FPS})

    def test_a_frame_that_fails_is_logged_and_the_next_comes(self):
        self.capture.raise_at = 1
        self.camera = Camera(self.settings)
        self.camera.add_frame_callback(self.frames.append)
        with self.assertLogs('modules.camera.webcam.camera', 'ERROR'):
            self.camera.start()
            self.assertTrue(wait_for(lambda: len(self.frames) > 1))
        self.assertTrue(self.camera.is_alive())

    def test_stop_releases_the_device(self):
        self.camera = Camera(self.settings)
        self.camera.start()
        self.camera.stop()
        self.camera.join()
        self.assertTrue(self.capture.released)
        self.assertFalse(self.camera.connected)
        self.camera = None

    def test_a_device_that_does_not_open_is_a_warning(self):
        self.capture.opens = False
        self.camera = Camera(self.settings)
        with self.assertLogs('modules.camera.webcam.camera', 'WARNING'):
            self.camera.start()
        self.assertFalse(self.camera.connected)
        self.assertTrue(self.capture.released)
        self.camera.join()                      # never started: nothing to join
        self.camera = None


if __name__ == '__main__':
    unittest.main()
