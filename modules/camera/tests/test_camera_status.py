"""A camera's status: each stream's verdict on its rate, and the camera's verdict combined from its parts (not running,
the worst part)."""

import math
import unittest
from dataclasses import dataclass

from modules.camera import CameraParts, ImuReadout, ImuSettings, SourceSettings, StreamMeter, StreamSettings
from modules.camera.geometry import TILT_STEP
from modules.settings import BaseSettings
from modules.utils import Verdict


def _initialized[T: BaseSettings](settings: T) -> T:
    settings.initialize()
    return settings


def _meter(name: str, rate: float) -> StreamMeter:
    """A stream whose items came at `rate` per s for a second."""
    meter = StreamMeter(_initialized(StreamSettings()), name)
    for index in range(int(rate) + 1):
        meter.add(index / rate, index / rate - 0.02)
    return meter


class TestStreamMeter(unittest.TestCase):
    def test_within_five_percent_is_green(self) -> None:
        for rate in (30.0, 29.0, 31.0):
            meter = _meter('video', rate)
            meter.update(1.0, 30.0)
            self.assertEqual(meter.settings.health, Verdict.GREEN, rate)

    def test_off_the_requested_rate_is_amber_and_says_why(self) -> None:
        meter = _meter('video', 20.0)
        meter.update(1.0, 30.0)
        self.assertEqual(meter.settings.health, Verdict.AMBER)
        self.assertEqual(meter.reason, 'video 20.0 fps of 30')

    def test_its_light_holds_its_reason_while_off(self) -> None:
        meter = _meter('video', 20.0)
        meter.update(1.0, 30.0)
        self.assertEqual(meter.settings.reason, 'video 20.0 fps of 30')
        meter.update(1.0, 20.0)
        self.assertEqual(meter.settings.reason, '')

    def test_without_a_requested_rate_it_is_gray(self) -> None:
        meter = _meter('video', 20.0)
        meter.update(1.0)
        self.assertEqual(meter.settings.health, Verdict.GREY)

    def test_rate_and_latency_into_the_group(self) -> None:
        meter = _meter('depth', 30.0)
        meter.update(1.0, 30.0)
        self.assertAlmostEqual(meter.settings.fps, 30.0, delta=0.1)
        self.assertAlmostEqual(meter.settings.latency, 20.0, delta=0.1)

    def test_a_reset_is_0_and_nan(self) -> None:
        meter = _meter('video', 30.0)
        meter.update(1.0, 30.0)
        meter.reset()
        self.assertEqual(meter.settings.fps, 0.0)
        self.assertTrue(math.isnan(meter.settings.latency))


class TestCameraParts(unittest.TestCase):
    def parts(self, video: float = 30.0, depth: float = 30.0, bumped: bool = False) -> CameraParts:
        """A camera of video, depth and IMU, each judged."""
        video_meter, depth_meter = _meter('video', video), _meter('depth', depth)
        video_meter.update(1.0, 30.0)
        depth_meter.update(1.0, 30.0)
        imu = ImuReadout(_initialized(ImuSettings()))
        imu.hold(12.0, 0.5)
        imu.check(0, 12.0 + (2 * TILT_STEP if bumped else 0.0), 0.5)
        return CameraParts(_initialized(SourceSettings()), video_meter, depth_meter, imu)

    def test_not_running_is_red(self) -> None:
        parts = self.parts()
        parts.update(False)
        self.assertEqual((parts.settings.health, parts.status.reason), (Verdict.RED, 'not running'))

    def test_the_device_is_a_part(self) -> None:
        @dataclass
        class Device:
            name: str = 'device'
            health: Verdict = Verdict.AMBER
            reason: str = 'on USB, not ETHERNET'

        video = _meter('video', 30.0)
        video.update(1.0, 30.0)
        parts = CameraParts(_initialized(SourceSettings()), video, device=Device())
        parts.update(True)
        self.assertEqual((parts.status.verdict, parts.status.reason), (Verdict.AMBER, 'on USB, not ETHERNET'))
        self.assertEqual(parts.status.parts, {'device': Verdict.AMBER, 'video': Verdict.GREEN})

    def test_all_parts_green_is_green(self) -> None:
        parts = self.parts()
        parts.update(True)
        self.assertEqual(parts.status.verdict, Verdict.GREEN)
        self.assertEqual(parts.status.parts, {'video': Verdict.GREEN, 'depth': Verdict.GREEN, 'imu': Verdict.GREEN})
        self.assertEqual(parts.status.deviation, (0.0, 0.0))

    def test_it_is_the_worst_part_s(self) -> None:
        parts = self.parts(depth=20.0, bumped=True)
        parts.update(True)
        self.assertEqual(parts.settings.health, Verdict.AMBER)
        self.assertTrue(parts.status.reason.startswith('depth 20.0 fps of 30, bumped'))

    def test_its_light_holds_its_reason_while_off(self) -> None:
        parts = self.parts(depth=20.0)
        parts.update(False)
        self.assertEqual(parts.settings.reason, 'not running')
        parts.update(True)
        self.assertEqual(parts.settings.reason, 'depth 20.0 fps of 30')
        green = self.parts()
        green.update(True)
        self.assertEqual(green.settings.reason, '')

    def test_a_gray_part_counts_as_green(self) -> None:
        video = _meter('video', 20.0)
        video.update(1.0)
        parts = CameraParts(_initialized(SourceSettings()), video)
        parts.update(True)
        self.assertEqual(parts.status.verdict, Verdict.GREEN)
        self.assertIsNone(parts.status.deviation)


if __name__ == '__main__':
    unittest.main()
