"""What a frame carries: the mirror the camera leaves to the host, and the reprojection, the tilt correction's through
the mount. Runs without a device. On a depthai 3 install (`.venv`)."""

import unittest
from datetime import timedelta
from unittest.mock import MagicMock

import numpy as np

from modules.camera import CameraFrame, FrameType, ReprojectionPlacement
from modules.camera.oak4 import Oak4CameraSettings
from modules.camera.oak4.camera import Camera

def emitted(camera: Camera) -> CameraFrame:
    frames: list[CameraFrame] = []
    camera.running = True                               # as an open camera is
    camera.add_frame_callback(frames.append)
    camera._emit_frame(FrameType.VIDEO, np.zeros((6, 4), np.uint8), 1.0, 1.0, nv12=True)
    return frames[0]


class FrameFlagsTest(unittest.TestCase):
    def test_a_frame_carries_the_mirror_the_camera_leaves_to_the_host(self) -> None:
        camera = Camera(Oak4CameraSettings(mirror=True))
        camera.mirror_on_host = True
        self.assertTrue(emitted(camera).mirror)

    def test_a_camera_at_mount_0_sends_no_reprojection_without_a_tilt(self) -> None:
        self.assertIsNone(emitted(Camera(Oak4CameraSettings())).reprojection)

    def test_a_color_camera_turned_sends_its_mount_s_turn(self) -> None:
        camera = Camera(Oak4CameraSettings(mount=180))
        camera.tilt_correction.update(float('nan'), float('nan'), None, (4, 4))
        reprojection = emitted(camera).reprojection
        assert reprojection is not None
        self.assertEqual(reprojection.mount, -180)      # the frame's rows run against the lens's

    def test_a_tilt_goes_through_the_mount(self) -> None:
        camera = Camera(Oak4CameraSettings(mount=90, tilt_correction=True))
        camera.tilt_correction.update(-20.0, 90.0, [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], (640, 480))
        reprojection = emitted(camera).reprojection
        assert reprojection is not None
        self.assertEqual((reprojection.size, reprojection.tilt), ((480, 640), 20.0))

    def test_the_view_tilt_is_the_correction_s(self) -> None:
        camera = Camera(Oak4CameraSettings(view_tilt=12.0, tilt_correction=False))
        self.assertEqual((camera.tilt_correction.view_tilt, camera.tilt_correction.enabled), (12.0, False))

    def test_the_color_placed_on_the_device_refuses_at_open(self) -> None:
        with self.assertRaisesRegex(ValueError, "color frame.*grey only.*reprojection_placement DEVICE"):
            Camera(Oak4CameraSettings(reprojection_placement=ReprojectionPlacement.DEVICE))

    def test_the_grey_frame_placed_on_the_pc_refuses_at_open(self) -> None:
        with self.assertRaisesRegex(ValueError, "grey frame.*reprojection_placement HOST"):
            Camera(Oak4CameraSettings(color=False))

    def test_no_frame_after_stop(self) -> None:
        camera = Camera(Oak4CameraSettings())
        emitted(camera)
        frames: list[CameraFrame] = []
        camera.add_frame_callback(frames.append)
        camera.stop()
        camera._emit_frame(FrameType.VIDEO, np.zeros((6, 4), np.uint8), 3.0, 3.0, nv12=True)
        self.assertEqual(frames, [])

    def test_a_frame_carries_the_exposure_and_iso_it_was_taken_with(self) -> None:
        settings = Oak4CameraSettings()
        settings.sensor.exposure = 5000                    # the panel's, which the sensor need not use
        settings.sensor.iso = 800
        camera = Camera(settings)
        msg = MagicMock()
        msg.getExposureTime.return_value = timedelta(microseconds=8333)
        msg.getSensitivity.return_value = 1200
        readings = camera._frame_readings(msg)
        self.assertEqual((readings.exposure, readings.iso), (8333, 1200))


if __name__ == '__main__':
    unittest.main()
