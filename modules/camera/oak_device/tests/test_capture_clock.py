"""The capture time of a depthai message on our clock: its stamp on depthai's clock through the device's one offset.
Runs on either depthai install (`.venv`, `.venv-oakd`)."""

import time
import unittest
from datetime import timedelta

import depthai as dai

from modules.camera.oak_device import capture_clock
from modules.camera.oak_device.capture_clock import capture_time, clock_offset


class FakeMessage:
    """A message captured `age` seconds before it was made, as depthai stamps one."""
    def __init__(self, age: float) -> None:
        self._timestamp: timedelta = capture_clock.clock_now() - timedelta(seconds=age)

    def getTimestamp(self) -> timedelta:
        return self._timestamp


class StampedMessage:
    """A message with a given stamp on depthai's clock."""
    def __init__(self, stamp: timedelta) -> None:
        self._timestamp: timedelta = stamp

    def getTimestamp(self) -> timedelta:
        return self._timestamp


class CaptureTimeTest(unittest.TestCase):
    def test_a_message_is_stamped_its_age_before_it_was_made(self) -> None:
        offset: float = clock_offset()
        before: float = time.perf_counter()
        message = FakeMessage(0.030)
        after: float = time.perf_counter()
        time.sleep(0.005)                   # handed over later: the stamp stays the capture's
        stamp: float = capture_time(message, offset)
        self.assertGreaterEqual(stamp, before - 0.030 - 0.001)
        self.assertLessEqual(stamp, after - 0.030 + 0.001)

    def test_messages_with_one_device_stamp_get_one_capture_time(self) -> None:
        offset: float = clock_offset()
        device_stamp: timedelta = capture_clock.clock_now()
        frame = capture_time(StampedMessage(device_stamp), offset)
        time.sleep(0.002)
        self.assertEqual(capture_time(StampedMessage(device_stamp), offset), frame)

    def test_the_offset_is_perf_counter_less_depthai_s_clock(self) -> None:
        self.assertLess(abs(clock_offset() - clock_offset()), 0.001)

    def test_a_capture_after_now_is_logged_once(self) -> None:
        capture_clock._future_capture_warned = False
        message = FakeMessage(-0.040)       # 40 ms after now
        with self.assertLogs('modules.camera.oak_device.capture_clock', 'WARNING') as logs:
            capture_time(message, clock_offset())
            capture_time(message, clock_offset())
        self.assertEqual(len(logs.records), 1)

    def test_depthai_s_clock_is_the_one_messages_are_stamped_on(self) -> None:
        self.assertIsInstance(dai.Clock.now(), timedelta)


if __name__ == '__main__':
    unittest.main()
