"""An OAK-D's thread keeps looking for its device: an open that fails or raises is tried again after the retry
interval, the device closed each time, until `stop()`, and a lost device opens again. Runs without a device, on a depthai 2 install (`.venv-oakd`)."""

import time
import unittest
from unittest import mock

from modules.camera import CameraSettings, ImuSettings, Projection
from modules.camera.oakd import Camera, OakDeviceSettings, OakReprojectionSettings, OakSensorSettings
from modules.camera.oakd import camera as oakd_camera


class RetryTest(unittest.TestCase):
    def _run_until(self, camera: Camera, tries: int) -> None:
        camera.start()
        deadline: float = time.perf_counter() + 2.0
        while camera.opens < tries and time.perf_counter() < deadline:
            time.sleep(0.005)
        camera.stop()
        camera.join(2.0)
        self.assertFalse(camera.is_alive())

    def _camera(self, open_result) -> Camera:
        camera = Camera(CameraSettings(), detector=mock.MagicMock(), projection=Projection.CYLINDRICAL, fov=127.0, device=OakDeviceSettings(device_id='TEST'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=OakReprojectionSettings())
        camera.opens = 0                                            # pyright: ignore[reportAttributeAccessIssue]
        camera.closes = 0                                           # pyright: ignore[reportAttributeAccessIssue]

        def fake_open() -> bool:
            camera.opens += 1                                       # pyright: ignore[reportAttributeAccessIssue]
            return open_result()

        def fake_close() -> None:
            camera.closes += 1                                      # pyright: ignore[reportAttributeAccessIssue]

        camera._open = fake_open                                    # pyright: ignore[reportAttributeAccessIssue]
        camera._close = fake_close                                  # pyright: ignore[reportAttributeAccessIssue]
        return camera

    def test_a_failed_open_is_tried_again(self) -> None:
        with mock.patch.object(oakd_camera, 'RETRY_INTERVAL', 0.01):
            camera = self._camera(lambda: False)
            self._run_until(camera, 3)
        self.assertGreaterEqual(camera.opens, 3)                    # pyright: ignore[reportAttributeAccessIssue]
        self.assertEqual(camera.closes, camera.opens)               # pyright: ignore[reportAttributeAccessIssue]

    def test_a_raising_open_is_logged_closed_and_tried_again(self) -> None:
        def raising() -> bool:
            raise RuntimeError('no pipeline')

        with mock.patch.object(oakd_camera, 'RETRY_INTERVAL', 0.01), self.assertLogs(oakd_camera.logger, 'ERROR') as logs:
            camera = self._camera(raising)
            self._run_until(camera, 3)
        self.assertGreaterEqual(camera.opens, 3)                    # pyright: ignore[reportAttributeAccessIssue]
        self.assertEqual(camera.closes, camera.opens)               # pyright: ignore[reportAttributeAccessIssue]
        self.assertIn('TEST camera error', logs.output[0])

    def _camera_with_device(self, closed: bool) -> Camera:
        """A camera whose opens succeed with a device that `isClosed()` reports lost or not."""
        camera = self._camera(lambda: True)
        fake_open = camera._open

        def open_device() -> bool:
            camera.device = mock.MagicMock(**{'isClosed.return_value': closed})
            return fake_open()

        camera._open = open_device                                  # pyright: ignore[reportAttributeAccessIssue]
        return camera

    def test_a_lost_device_opens_the_camera_again(self) -> None:
        with mock.patch.object(oakd_camera, 'DEVICE_CHECK', 0.001), self.assertLogs(oakd_camera.logger, 'WARNING'):
            camera = self._camera_with_device(closed=True)
            self._run_until(camera, 3)
        self.assertGreaterEqual(camera.opens, 3)                    # pyright: ignore[reportAttributeAccessIssue]

    def test_an_open_device_stays_open(self) -> None:
        with mock.patch.object(oakd_camera, 'DEVICE_CHECK', 0.001):
            camera = self._camera_with_device(closed=False)
            camera.start()
            time.sleep(0.05)
            opens: int = camera.opens                               # pyright: ignore[reportAttributeAccessIssue]
            camera.stop()
            camera.join(2.0)
        self.assertEqual(opens, 1)

    def test_a_stop_ends_the_wait_between_tries(self) -> None:
        with mock.patch.object(oakd_camera, 'RETRY_INTERVAL', 60.0):
            camera = self._camera(lambda: False)
            started: float = time.perf_counter()
            self._run_until(camera, 1)
        self.assertLess(time.perf_counter() - started, 2.0)


if __name__ == '__main__':
    unittest.main()
