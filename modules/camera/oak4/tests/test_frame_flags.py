"""What a frame carries: the mirror the camera leaves to the host, and the reprojection, the tilt correction's through
the rotation. Runs without a device. On a depthai 3 install (`.venv`)."""

import unittest
from unittest.mock import MagicMock

import depthai as dai
import numpy as np

from modules.camera import CameraFrame, CameraSettings, FrameType, ImuSettings, Projection
from modules.camera.oak4 import DepthSettings, Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings
from modules.camera.oak4.camera import Camera


def with_models(depth: DepthSettings | None = None, projection: Projection = Projection.PERSPECTIVE, **reprojection) -> Camera:
    """A camera with a pipeline, which straightens its models' copy itself."""
    return Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings(**reprojection), depth=depth, pipeline=MagicMock(), projection=projection)


def emitted(camera: Camera) -> CameraFrame:
    frames: list[CameraFrame] = []
    camera.running = True                               # as an open camera is
    camera.add_frame_callback(frames.append)
    camera._emit_frame(FrameType.VIDEO, np.zeros((6, 4), np.uint8), 1.0, 1.0, nv12=True)
    return frames[0]


class FrameFlagsTest(unittest.TestCase):
    def test_a_frame_carries_the_mirror_the_camera_leaves_to_the_host(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings(mirror=True))
        camera.mirror = True
        self.assertTrue(emitted(camera).mirror)

    def test_a_camera_at_rotation_0_sends_no_reprojection_without_a_tilt(self) -> None:
        self.assertIsNone(emitted(Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())).reprojection)

    def test_a_color_camera_turned_sends_its_rotation(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings(rotation=180))
        camera.tilt_correction.update(float('nan'), float('nan'), None, (4, 4))
        reprojection = emitted(camera).reprojection
        assert reprojection is not None
        self.assertEqual(reprojection.rotation, -180)      # the frame's rows run against the lens's

    def test_a_tilt_goes_through_the_rotation(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings(rotation=90, tilt_correction=True))
        camera.tilt_correction.update(-20.0, 90.0, [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], (640, 480))
        reprojection = emitted(camera).reprojection
        assert reprojection is not None
        self.assertEqual((reprojection.size, reprojection.tilt), ((480, 640), 20.0))

    def test_the_view_tilt_is_the_correction_s(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings(view_tilt=12.0, tilt_correction=False))
        self.assertEqual((camera.tilt_correction.view_tilt, camera.tilt_correction.enabled), (12.0, False))

    def test_the_color_is_delivered_alike_with_models_or_without(self) -> None:
        for camera in (Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings(mirror=True, tilt_correction=True)), with_models(mirror=True, tilt_correction=True)):
            lens = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
            camera._intrinsics = lens
            camera.frame_size = (640, 480)
            camera._update_correction(-20.0, 0.0)
            frame = emitted(camera)
            assert frame.reprojection is not None
            self.assertEqual((frame.reprojection.tilt, frame.mirror, frame.straightened, frame.intrinsics), (20.0, True, False, lens))

    def test_the_sensor_s_frames_are_not_straight_with_models_or_without(self) -> None:
        self.assertFalse(emitted(Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())).straightened)
        self.assertFalse(emitted(with_models()).straightened)

    def test_a_depth_is_never_straight(self) -> None:
        for camera in (Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings()), with_models()):
            frames: list[CameraFrame] = []
            camera.running = True
            camera.add_frame_callback(frames.append)
            camera._emit_frame(FrameType.DEPTH, np.zeros((6, 4), np.uint16), 1.0, 1.0)
            self.assertFalse(frames[0].straightened)

    def test_what_the_models_find_is_in_the_straight_image(self) -> None:
        camera = with_models()
        found: list = []
        camera.running = True
        camera.add_tracklet_callback(found.append)
        camera._emit_tracklets([], 1.0, 1.0, None)
        self.assertEqual([(type(each).__name__, each.straightened) for each in found], [('CameraTracklets', True)])

    def test_a_new_reprojection_goes_to_the_device_once(self) -> None:
        camera = with_models()
        camera._intrinsics = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
        camera.frame_size = (640, 480)
        queue = MagicMock()
        camera._warp_queue = queue
        for tilt in (-20.0, -20.1, -21.0):          # the second is below TILT_STEP
            camera._update_correction(tilt, 0.0)
        self.assertEqual(queue.send.call_count, 2)

    def test_models_take_depth_and_refuse_a_panorama(self) -> None:
        with self.assertRaisesRegex(ValueError, "color frame: models with projection CYLINDRICAL"):
            with_models(projection=Projection.CYLINDRICAL)
        depth = DepthSettings()
        with_models(depth)
        Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings(), depth=depth, projection=Projection.CYLINDRICAL)    # without models it runs both

    def test_no_frame_after_stop(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        emitted(camera)
        frames: list[CameraFrame] = []
        camera.add_frame_callback(frames.append)
        camera.stop()
        camera._emit_frame(FrameType.VIDEO, np.zeros((6, 4), np.uint8), 3.0, 3.0, nv12=True)
        self.assertEqual(frames, [])


if __name__ == '__main__':
    unittest.main()
