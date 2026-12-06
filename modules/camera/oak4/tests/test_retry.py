"""The camera keeps trying: a failed open waits and tries again, with its callbacks kept, and a device depthai
reports lost opens the camera again. Runs without a device. On a depthai 3 install (`.venv`)."""

import math
import time
import unittest
from unittest.mock import MagicMock, patch

import depthai as dai

from modules.camera import CameraSettings, ImuSettings
from modules.camera.oak4 import DepthSettings, Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings
from modules.camera.oak4.camera import Camera
from modules.utils import Verdict

CAMERA: str = 'modules.camera.oak4.camera'


class FakeOpenCamera(Camera):
    """Opens without a device; at its first open depthai reports `state`, or nothing; its close reports FAILED, as our
    own close does."""

    def __init__(self, stop_after: int, state: dai.DeviceState | None = None) -> None:
        super().__init__(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        self.state: dai.DeviceState | None = state
        self.stop_after: int = stop_after
        self.opens: int = 0
        self.closes: int = 0

    def _open(self) -> bool:
        self.opens += 1
        self._lost.clear()                                          # as `_open` does
        if self.opens >= self.stop_after:
            self.stop()
        if self.state is not None and self.opens == 1:
            self._device_state(MagicMock(), self.state)
        return True

    def _close(self) -> None:
        self.closes += 1
        self._device_state(MagicMock(), dai.DeviceState.FAILED)


@patch(f'{CAMERA}.RETRY_INTERVAL', 0.001)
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

    def test_a_device_reported_lost_opens_the_camera_again(self) -> None:
        for state in (dai.DeviceState.DISCONNECTED, dai.DeviceState.RECONNECTING, dai.DeviceState.FAILED):
            camera = FakeOpenCamera(stop_after=2, state=state)
            with self.assertLogs(CAMERA, 'WARNING'):
                camera.run()
            self.assertEqual((camera.opens, camera.closes), (2, 2))

    def test_a_wait_that_raises_closes_the_camera_and_logs_its_traceback(self) -> None:
        camera = FakeOpenCamera(stop_after=2)

        def raising() -> None:
            raise RuntimeError('lost')

        camera._wait_open = raising                                 # pyright: ignore[reportAttributeAccessIssue]
        with self.assertLogs(CAMERA, 'WARNING') as logs:
            camera.run()
        self.assertEqual((camera.opens, camera.closes), (2, 2))
        self.assertIsNotNone(logs.records[0].exc_info)

    def run_for(self, camera: FakeOpenCamera, seconds: float) -> int:
        """The opens in `seconds` of the camera's thread."""
        camera.start()
        time.sleep(seconds)
        opens: int = camera.opens
        camera.stop()
        camera.join(timeout=2)
        return opens

    def test_a_running_device_keeps_it_open(self) -> None:
        for state in (dai.DeviceState.RUNNING, None):
            self.assertEqual(self.run_for(FakeOpenCamera(stop_after=10, state=state), 0.05), 1)

    def test_the_failed_of_its_own_close_leaves_the_next_open_open(self) -> None:
        camera = FakeOpenCamera(stop_after=10, state=dai.DeviceState.DISCONNECTED)
        with self.assertLogs(CAMERA, 'WARNING'):
            self.assertEqual(self.run_for(camera, 0.05), 2)

    def test_a_state_reported_during_a_close_leaves_the_next_open_open(self) -> None:
        camera = Camera(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        camera._device_state(MagicMock(), dai.DeviceState.FAILED)  # our own close's
        with patch(f'{CAMERA}.get_device_list', lambda **kwargs: []), self.assertLogs(CAMERA, 'WARNING'):
            camera._open()
        self.assertFalse(camera._lost.is_set())
        camera._wake.close()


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
