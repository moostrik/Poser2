"""Tests for FPS: a rate over the last seconds, from the gaps between arrivals."""

import math
import unittest

from modules.utils import FPS


class TestFps(unittest.TestCase):
    def feed(self, fps: FPS, stamps: list[float]) -> float:
        for stamp in stamps:
            fps.processed(stamp)
        return stamps[-1]

    def test_a_steady_rate_is_its_average_and_its_low(self):
        fps = FPS()
        self.assertEqual(fps.get_rate_average(1.0), 0.0)
        now = self.feed(fps, [i / 60.0 for i in range(1200)])          # 20 s at 60 fps
        self.assertAlmostEqual(fps.get_rate_average(now), 60.0, places=3)
        self.assertAlmostEqual(fps.get_rate_low(now), 60.0, places=3)

    def test_one_hiccup_lowers_the_average_and_not_the_low(self):
        fps = FPS()
        now = self.feed(fps, [i / 60.0 + (0.5 if i >= 900 else 0.0) for i in range(1200)])
        self.assertLess(fps.get_rate_average(now), 58.0)
        self.assertAlmostEqual(fps.get_rate_low(now), 60.0, places=3)

    def test_a_stopped_stream_falls_to_0(self):
        fps = FPS()
        now = self.feed(fps, [i / 60.0 for i in range(1200)])
        self.assertAlmostEqual(fps.get_rate_average(now + 5.0), 30.0, delta=0.2)
        self.assertEqual(fps.get_rate_average(now + 10.1), 0.0)
        self.assertEqual(fps.get_rate_low(now + 10.1), 0.0)

    def test_its_age_is_the_time_since_the_last_event(self):
        fps = FPS()
        self.assertTrue(math.isnan(fps.get_age(1.0)))
        self.feed(fps, [1.0, 2.0])
        self.assertEqual(fps.get_age(2.5), 0.5)
        fps.reset()
        self.assertTrue(math.isnan(fps.get_age(3.0)))


if __name__ == '__main__':
    unittest.main()
