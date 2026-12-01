"""What a frame carries: the mirror the camera leaves to the host, and the reprojection, the tilt correction's through
the rotation. Runs without a device. On a depthai 3 install (`.venv`)."""

import struct
import unittest
from datetime import timedelta
from unittest.mock import MagicMock

import depthai as dai
import numpy as np

from modules.camera import CameraFrame, FrameType, PerspectiveReprojection, Projection, ReprojectionPlacement
from modules.camera.oak4 import DepthSettings, Oak4CameraSettings
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.pose_crop import CROPS_FORMAT


def on_device(depth: DepthSettings | None = None, **settings) -> Camera:
    return Camera(Oak4CameraSettings(**settings), depth=depth, reprojection_placement=ReprojectionPlacement.CAMERA)


def emitted(camera: Camera) -> CameraFrame:
    frames: list[CameraFrame] = []
    camera.running = True                               # as an open camera is
    camera.add_frame_callback(frames.append)
    camera._emit_frame(FrameType.VIDEO, np.zeros((6, 4), np.uint8), 1.0, 1.0, nv12=True)
    return frames[0]


class FrameFlagsTest(unittest.TestCase):
    def test_a_frame_carries_the_mirror_the_camera_leaves_to_the_host(self) -> None:
        camera = Camera(Oak4CameraSettings(mirror=True))
        camera.mirror = True
        self.assertTrue(emitted(camera).mirror)

    def test_a_camera_at_rotation_0_sends_no_reprojection_without_a_tilt(self) -> None:
        self.assertIsNone(emitted(Camera(Oak4CameraSettings())).reprojection)

    def test_a_color_camera_turned_sends_its_rotation(self) -> None:
        camera = Camera(Oak4CameraSettings(rotation=180))
        camera.tilt_correction.update(float('nan'), float('nan'), None, (4, 4))
        reprojection = emitted(camera).reprojection
        assert reprojection is not None
        self.assertEqual(reprojection.rotation, -180)      # the frame's rows run against the lens's

    def test_a_tilt_goes_through_the_rotation(self) -> None:
        camera = Camera(Oak4CameraSettings(rotation=90, tilt_correction=True))
        camera.tilt_correction.update(-20.0, 90.0, [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], (640, 480))
        reprojection = emitted(camera).reprojection
        assert reprojection is not None
        self.assertEqual((reprojection.size, reprojection.tilt), ((480, 640), 20.0))

    def test_the_view_tilt_is_the_correction_s(self) -> None:
        camera = Camera(Oak4CameraSettings(view_tilt=12.0, tilt_correction=False))
        self.assertEqual((camera.tilt_correction.view_tilt, camera.tilt_correction.enabled), (12.0, False))

    def test_the_color_placed_on_the_device_is_straight_and_mirrored_when_delivered(self) -> None:
        camera = on_device(mirror=True, tilt_correction=True)
        self.assertTrue(camera.warps)
        camera._intrinsics = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
        camera.frame_size = (640, 480)
        camera._update_correction(-20.0, 0.0)
        frame = emitted(camera)
        self.assertEqual((frame.reprojection, frame.mirror, frame.straightened), (None, False, True))
        view = camera.tilt_correction.reprojection
        assert isinstance(view, PerspectiveReprojection) and frame.intrinsics is not None
        self.assertAlmostEqual(frame.intrinsics[0][0], float(view.intrinsics[0, 0]))      # the straight frame's lens
        self.assertNotAlmostEqual(frame.intrinsics[0][0], 500.0)

    def test_the_color_at_pc_and_the_grey_say_whether_they_are_straight(self) -> None:
        self.assertFalse(emitted(Camera(Oak4CameraSettings())).straightened)
        self.assertTrue(emitted(on_device(color=False)).straightened)

    def test_a_depth_is_never_straight(self) -> None:
        for camera in (Camera(Oak4CameraSettings()), on_device(color=False)):
            frames: list[CameraFrame] = []
            camera.running = True
            camera.add_frame_callback(frames.append)
            camera._emit_frame(FrameType.DEPTH, np.zeros((6, 4), np.uint16), 1.0, 1.0)
            self.assertFalse(frames[0].straightened)

    def test_what_the_models_find_is_marked_as_they_saw_the_frame(self) -> None:
        for camera, straight in ((Camera(Oak4CameraSettings()), False), (on_device(), True), (on_device(color=False), True)):
            found: list = []
            camera.running = True
            for add in (camera.add_tracklet_callback, camera.add_crops_callback, camera.add_poses_callback):
                add(found.append)
            camera._emit_tracklets([], 1.0, 1.0)
            message = MagicMock(**{'getData.return_value': struct.pack(CROPS_FORMAT, True), 'getSequenceNum.return_value': 0,
                                   'getTimestamp.return_value': dai.Clock.now()})
            camera._crops_callback('', message)
            message.getData.return_value = b''
            camera._poses_callback('', message)
            self.assertEqual([(type(each).__name__, each.straightened) for each in found],
                             [('CameraTracklets', straight), ('CameraCrops', straight), ('CameraPoses', straight)])

    def test_a_new_reprojection_goes_to_the_device_once(self) -> None:
        camera = on_device()
        camera._intrinsics = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
        camera.frame_size = (640, 480)
        queue = MagicMock()
        camera._warp_queue = queue
        for tilt in (-20.0, -20.1, -21.0):          # the second is below TILT_STEP
            camera._update_correction(tilt, 0.0)
        self.assertEqual(queue.send.call_count, 2)

    def test_the_color_placed_on_the_device_refuses_a_panorama_and_depth(self) -> None:
        with self.assertRaisesRegex(ValueError, "color frame.*CAMERA with projection CYLINDRICAL"):
            on_device(projection=Projection.CYLINDRICAL)
        depth = DepthSettings()
        with self.assertRaisesRegex(ValueError, "color frame.*CAMERA with depth"):
            on_device(depth)
        Camera(Oak4CameraSettings(projection=Projection.CYLINDRICAL), depth=depth)      # at PC it runs both

    def test_the_grey_frame_placed_on_the_pc_refuses_at_open(self) -> None:
        with self.assertRaisesRegex(ValueError, "grey frame.*reprojection_placement PC"):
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
