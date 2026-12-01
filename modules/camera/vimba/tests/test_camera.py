"""Tests for the Vimba frame path against a fake frame (no camera, no thread started), and for the
thread that opens the camera again against a fake camera (no Vimba system started). All but the rotation's need the
binding, so they run where the Vimba SDK is installed."""

import contextlib
import time
import unittest
from unittest import mock

import numpy as np

from modules.camera import CameraFrame, straight_image
from modules.camera.vimba import Camera, VimbaCameraSettings
from modules.camera.vimba.device import CameraSetup, NoCamera, VIMBA_ERROR, wait_done
from modules.utils import Waker

if VIMBA_ERROR is None:
    from vendor.vimbapython import FrameStatus


class FakeFrame:
    def __init__(self, value: int, complete: bool = True) -> None:
        self.buffer = np.full((4, 6, 3), value, dtype=np.uint8)     # the driver's, reused
        self.complete = complete

    def get_status(self):
        return FrameStatus.Complete if self.complete else FrameStatus.Incomplete

    def as_numpy_ndarray(self) -> np.ndarray:
        return self.buffer


class FakeCamera:
    def __init__(self) -> None:
        self.queued: list[FakeFrame] = []

    def queue_frame(self, frame: FakeFrame) -> None:
        self.queued.append(frame)


class TestRotation(unittest.TestCase):
    """The hand-over's flags, without the SDK: the frame keeps its pixels and carries the settings' rotation."""

    def test_the_rotation_goes_on_the_frame_with_its_pixels_as_delivered(self):
        settings = VimbaCameraSettings(rotation=90)
        settings.initialize()
        cam = Camera(settings)
        frames: list[CameraFrame] = []
        cam.add_frame_callback(frames.append)
        image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        try:
            cam._emit(image, 1.0)
        finally:
            cam.stop()
            cam.join()
        self.assertEqual(len(frames), 1)
        reprojection = frames[0].reprojection
        assert reprojection is not None
        self.assertEqual((reprojection.rotation, reprojection.size), (90, (4, 6)))
        np.testing.assert_array_equal(frames[0].image, image)

    def test_smile_s_rotation_90_and_mirror_show_today_s_transpose(self):
        """smile's Vimba was `rotate90`, a transpose: rotation 90 with the mirror shows the same image."""
        settings = VimbaCameraSettings(rotation=90, mirror=True)
        settings.initialize()
        cam = Camera(settings)
        frames: list[CameraFrame] = []
        cam.add_frame_callback(frames.append)
        image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        try:
            cam._emit(image, 1.0)
        finally:
            cam.stop()
            cam.join()
        np.testing.assert_array_equal(straight_image(frames[0]), image.transpose(1, 0, 2))


@unittest.skipIf(VIMBA_ERROR is not None, 'Vimba is not installed')
class TestVimbaCam(unittest.TestCase):
    def setUp(self):
        self.settings = VimbaCameraSettings()
        self.settings.initialize()
        self.cam = Camera(self.settings)
        self.cam.running = True
        self.camera = FakeCamera()
        self.frames: list[CameraFrame] = []
        self.cam.add_frame_callback(self.frames.append)

    def tearDown(self):
        self.cam.stop()
        self.cam.join()

    def test_a_complete_frame_is_copied_stamped_and_given_back(self):
        frame = FakeFrame(10)
        before = time.perf_counter()
        self.cam._frame_handler(self.camera, frame)
        self.assertEqual(self.camera.queued, [frame])
        frame.buffer[:] = 99                                # the driver reuses the buffer
        self.assertEqual(len(self.frames), 1)
        self.assertEqual(int(self.frames[0].image[0, 0, 0]), 10)
        self.assertGreaterEqual(self.frames[0].timestamp, before)
        self.assertLessEqual(self.frames[0].timestamp, time.perf_counter())

    def test_the_frame_carries_its_rotation_and_mirror(self):
        self.cam.rotation = 90
        self.settings.mirror = True
        buffer = FakeFrame(0)
        buffer.buffer[0, 0] = 7                             # top left
        self.cam._frame_handler(self.camera, buffer)
        frame = self.frames[0]
        self.assertEqual(frame.image.shape, (4, 6, 3))      # as delivered
        self.assertEqual(int(frame.image[0, 0, 0]), 7)
        self.assertIsNotNone(frame.reprojection)
        self.assertTrue(frame.mirror)
        self.assertFalse(frame.straightened)

    def test_an_incomplete_frame_is_skipped_counted_and_given_back(self):
        frame = FakeFrame(10, complete=False)
        self.cam._frame_handler(self.camera, frame)
        self.assertEqual(self.camera.queued, [frame])
        self.assertEqual(self.frames, [])
        self.assertEqual(self.cam.control._drop_warning.total, 1)

    def test_no_frame_goes_out_while_stopped(self):
        self.cam.running = False
        frame = FakeFrame(10)
        self.cam._frame_handler(self.camera, frame)
        self.assertEqual(self.camera.queued, [frame])
        self.assertEqual(self.frames, [])

    def test_a_failing_callback_does_not_stop_the_others(self):
        def fail(frame: CameraFrame) -> None:
            raise RuntimeError('a consumer failed')
        self.cam._frame_callbacks.clear()
        self.cam.add_frame_callback(fail)
        self.cam.add_frame_callback(self.frames.append)
        with self.assertLogs('modules.utils.broadcast', 'ERROR'):
            self.cam._frame_handler(self.camera, FakeFrame(10))
        self.assertEqual(len(self.frames), 1)

    def test_stop_ends_the_wait_at_once(self):
        self.cam.stop()
        start = time.perf_counter()
        self.cam._waker.wait(start + 1.0)
        self.assertLess(time.perf_counter() - start, 0.1)


class StreamingCamera(FakeCamera):
    """A camera the thread can open and stream from; the test pushes its frames."""

    def __init__(self) -> None:
        super().__init__()
        self.handler = None
        self.streams: int = 0

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        pass

    def get_id(self) -> str:
        return 'fake'

    def start_streaming(self, handler, **kwargs) -> None:
        self.handler = handler
        self.streams += 1

    def stop_streaming(self) -> None:
        self.handler = None


def wait_for(condition, timeout: float = 3.0) -> bool:
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


@unittest.skipIf(VIMBA_ERROR is not None, 'Vimba is not installed')
class TestVimbaCamReopen(unittest.TestCase):
    def setUp(self):
        self.settings = VimbaCameraSettings()
        self.settings.user_set = 'UserSet2'
        self.settings.initialize()
        self.cam = Camera(self.settings)
        self.cam.control.update = lambda camera: None       # no features on the fake camera
        self.user_sets: list[str | None] = []              # the user set each open loaded
        self.frames: list[CameraFrame] = []
        self.cam.add_frame_callback(self.frames.append)
        self.camera = StreamingCamera()
        self.found: bool = True
        self.searches: int = 0

        def get_camera(serial):
            self.searches += 1
            if not self.found:
                raise NoCamera('no camera found')
            return self.camera

        vimba = mock.Mock()
        vimba.get_instance.return_value = contextlib.nullcontext()
        setup = CameraSetup(1500, 1200, 960, 46, 2)

        def setup_camera(camera, user_set, waker):
            self.user_sets.append(user_set)
            return setup
        for name, value in (('device.Vimba', vimba), ('camera.get_camera', get_camera),
                            ('camera.setup_camera', setup_camera), ('camera.FRAME_TIMEOUT', 0.1),
                            ('camera.RETRY_INTERVAL', 0.02), ('camera.STREAM_PAUSE', 0.02)):
            patcher = mock.patch(f'modules.camera.vimba.{name}', value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.cam.stop()
        self.cam.join()

    def push(self) -> bool:
        handler = self.camera.handler
        if handler is not None:
            handler(self.camera, FakeFrame(10))
        return bool(self.frames)

    def test_the_user_set_loaded_is_the_settings(self):
        self.cam.start()
        self.assertTrue(self.cam.connected)
        self.assertEqual(self.user_sets, ['UserSet2'])

    def test_a_camera_that_is_found_later_delivers(self):
        self.found = False
        self.cam.start()
        self.assertFalse(self.cam.connected)
        self.assertTrue(wait_for(lambda: self.searches > 2))        # it keeps looking
        self.assertFalse(self.cam.connected)
        self.found = True
        self.assertTrue(wait_for(self.push))
        self.assertTrue(self.cam.connected)
        self.assertEqual(self.frames[0].image.shape, (4, 6, 3))
        self.assertGreater(self.frames[0].timestamp, 0.0)

    def test_a_camera_whose_frames_stop_is_opened_again(self):
        self.cam.start()
        self.assertTrue(self.cam.connected)
        self.assertTrue(wait_for(self.push))
        self.assertEqual((self.searches, self.camera.streams), (1, 1))
        # no frames any more: searched for and streamed again, and the panel's values are sent again
        with mock.patch.object(self.cam.control, 'reset') as reset:
            self.assertTrue(wait_for(lambda: self.camera.streams > 1))
            reset.assert_called()
        self.frames.clear()
        self.assertTrue(wait_for(self.push))

    def test_frames_that_keep_coming_keep_the_stream(self):
        self.cam.start()
        end = time.perf_counter() + 0.4                             # four times the frame timeout
        while time.perf_counter() < end:
            self.push()
            time.sleep(0.01)
        self.assertEqual((self.searches, self.camera.streams), (1, 1))


class NeverDone:
    """A camera command that never finishes."""

    def is_done(self) -> bool:
        return False


class TestCommandWait(unittest.TestCase):
    def test_a_stop_ends_a_command_that_never_finishes(self):
        waker = Waker()
        self.addCleanup(waker.close)
        waker.set()                                     # stop() set it
        started = time.perf_counter()
        with self.assertRaises(NoCamera):
            wait_done(NeverDone(), waker, 'UserSetLoad')
        self.assertLess(time.perf_counter() - started, 0.5)

    def test_a_command_that_never_finishes_times_out(self):
        waker = Waker()
        self.addCleanup(waker.close)
        with mock.patch('modules.camera.vimba.device.COMMAND_TIMEOUT', 0.05), self.assertRaises(NoCamera):
            wait_done(NeverDone(), waker, 'GVSPAdjustPacketSize')


if __name__ == '__main__':
    unittest.main()
