"""The camera keeps trying: a failed open waits and tries again, with its callbacks kept, and frames
that stop open the camera again. Runs without a device. On a depthai 3 install (`.venv`)."""

import math
import time
import unittest
from unittest.mock import MagicMock, patch

from modules.camera import CameraSettings, ImuSettings
from modules.camera.oak4 import DepthSettings, Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings
from modules.camera.oak4.camera import Camera
from modules.utils import Verdict

CAMERA: str = 'modules.camera.oak4.camera'


class FakeOpenCamera(Camera):
    """Opens without a device, with the time of its last frame set by the test."""

    def __init__(self, last_frame_offset: float, stop_after: int) -> None:
        super().__init__(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        self.last_frame_offset: float = last_frame_offset
        self.stop_after: int = stop_after
        self.opens: int = 0
        self.closes: int = 0

    def _open(self) -> bool:
        self.opens += 1
        if self.opens >= self.stop_after:
            self.stop()
        self._last_frame = time.perf_counter() + self.last_frame_offset
        return True

    def _close(self) -> None:
        self.closes += 1


@patch(f'{CAMERA}.RETRY_INTERVAL', 0.001)
@patch(f'{CAMERA}.FRAME_CHECK', 0.001)
class RetryTest(unittest.TestCase):
    def test_a_failed_open_tries_again_with_its_callbacks_until_stopped(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        callback = lambda frame: None
        camera.add_frame_callback(callback)
        callbacks_at_try: list[bool] = []

        def no_device(**kwargs: object) -> list[str]:
            callbacks_at_try.append(bool(camera._frame_callbacks))
            if len(callbacks_at_try) == 3:
                camera.stop()
            return []

        with patch(f'{CAMERA}.get_device_list', no_device):
            camera.run()
        self.assertEqual(callbacks_at_try, [True, True, True])
        self.assertFalse(camera._frame_callbacks)

    def test_a_problem_logs_once(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        tries: list[int] = []

        def no_device(**kwargs: object) -> list[str]:
            tries.append(1)
            if len(tries) == 3:
                camera.stop()
            return []

        with patch(f'{CAMERA}.get_device_list', no_device), self.assertLogs(CAMERA, 'WARNING') as logs:
            camera.run()
        self.assertEqual(len(logs.records), 1)

    def test_a_search_that_raises_does_not_end_the_thread(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        tries: list[int] = []

        def broken(**kwargs: object) -> list[str]:
            tries.append(1)
            if len(tries) == 2:
                camera.stop()
            raise RuntimeError('no search')

        with patch(f'{CAMERA}.get_device_list', broken), self.assertLogs(CAMERA, 'WARNING'):
            camera.run()
        self.assertEqual(len(tries), 2)

    def test_a_device_that_will_not_open_is_tried_again(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        tries: list[int] = []

        def busy(info: object) -> None:
            tries.append(1)
            if len(tries) == 2:
                camera.stop()
            raise RuntimeError('in use')

        device = MagicMock(side_effect=busy)
        device.getAllAvailableDevices.return_value = []
        with patch(f'{CAMERA}.get_device_list', lambda **kwargs: ['x']), patch(f'{CAMERA}.find_device'), \
             patch(f'{CAMERA}.dai.Device', device), self.assertLogs(CAMERA, 'WARNING'):
            camera.run()
        self.assertEqual(len(tries), 2)

    def test_a_refused_pipeline_is_not_tried_again(self) -> None:
        builds: list[int] = []

        def refused(*args: object, **kwargs: object) -> None:
            builds.append(1)
            raise RuntimeError('no model')

        camera_pipeline = MagicMock()
        camera_pipeline.open.side_effect = refused
        camera = Camera(CameraSettings(), pipeline=camera_pipeline, device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        camera.add_frame_callback(lambda frame: None)
        with patch(f'{CAMERA}.get_device_list', lambda **kwargs: ['x']), patch(f'{CAMERA}.find_device'), \
             patch(f'{CAMERA}.dai.Device'), patch(f'{CAMERA}.dai.Pipeline'), patch(f'{CAMERA}.add_color_warp'), \
             patch(f'{CAMERA}.add_camera', return_value=(MagicMock(), None)), self.assertLogs(CAMERA, 'ERROR'):
            camera.run()
        self.assertEqual(len(builds), 1)
        self.assertFalse(camera.connected)
        self.assertFalse(camera._frame_callbacks)

    @patch(f'{CAMERA}.FRAME_TIMEOUT', 0.01)
    def test_frames_that_stop_open_the_camera_again(self) -> None:
        camera = FakeOpenCamera(last_frame_offset=0.0, stop_after=2)
        with self.assertLogs(CAMERA, 'WARNING'):
            camera.run()
        self.assertEqual((camera.opens, camera.closes), (2, 2))

    def test_a_wait_that_raises_closes_the_camera_and_logs_its_traceback(self) -> None:
        camera = FakeOpenCamera(last_frame_offset=100.0, stop_after=2)

        def raising() -> None:
            raise RuntimeError('lost')

        camera._watch_frames = raising                              # pyright: ignore[reportAttributeAccessIssue]
        with self.assertLogs(CAMERA, 'WARNING') as logs:
            camera.run()
        self.assertEqual((camera.opens, camera.closes), (2, 2))
        self.assertIsNotNone(logs.records[0].exc_info)

    def test_frames_that_come_keep_it_open(self) -> None:
        camera = FakeOpenCamera(last_frame_offset=100.0, stop_after=2)
        camera.start()
        time.sleep(0.05)
        opens: int = camera.opens
        camera.stop()
        camera.join(timeout=2)
        self.assertEqual(opens, 1)


class ConnectedTest(unittest.TestCase):
    def test_a_camera_that_never_opened_is_not_connected(self) -> None:
        self.assertFalse(Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings()).connected)

    def test_a_closed_camera_reads_no_rate(self) -> None:
        sensor, depth = Oak4SensorSettings(), DepthSettings()
        camera = Camera(CameraSettings(), depth=depth, device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=sensor, reprojection=Oak4ReprojectionSettings())
        sensor.fps = 60.0
        depth.latency = 46.0
        camera._close()
        self.assertEqual(sensor.fps, 0.0)
        self.assertTrue(math.isnan(depth.latency))

    def test_a_closed_camera_is_not_running_and_keeps_its_callbacks(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        camera.running = camera.settings.running = True
        camera.add_frame_callback(lambda frame: None)
        camera._close()
        self.assertFalse(camera.running)
        self.assertFalse(camera.settings.running)
        self.assertTrue(camera._frame_callbacks)

    def test_a_closed_camera_is_red(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        camera._close()
        camera.update(1.0)
        self.assertEqual((camera.status().verdict, camera.status().reason), (Verdict.RED, 'not running'))
        self.assertEqual(camera.settings.health, Verdict.RED)

    def test_another_link_than_the_user_s_is_amber(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        camera.running = True
        camera.device_readout.open('ETHERNET')
        camera.update(1.0)
        self.assertEqual(camera.status().verdict, Verdict.AMBER)
        self.assertTrue(camera.status().reason.startswith('on ETHERNET, not USB'))     # the device is the first part


if __name__ == '__main__':
    unittest.main()
