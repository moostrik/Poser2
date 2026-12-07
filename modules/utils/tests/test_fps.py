"""Tests for FPS: a rate over the last seconds, from the gaps between arrivals."""

import math
import unittest

from modules.utils import FPS, Verdict, output_verdict


class TestFps(unittest.TestCase):
    def feed(self, fps: FPS, stamps: list[float]) -> float:
        for stamp in stamps:
            fps.processed(stamp)
        return stamps[-1]

    @staticmethod
    def stamps(missed: int) -> list[float]:
        """20 s of 60 Hz refreshes, one in `missed` frames shown for two; 0 is none."""
        now, stamps = 0.0, []
        for frame in range(1200):
            now += (2.0 if missed and frame % missed == 0 else 1.0) / 60.0
            stamps.append(now)
        return stamps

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

    def test_the_low_of_a_share_is_the_rate_at_it(self):
        fps = FPS()
        now = self.feed(fps, self.stamps(missed=20))                        # 5 in 100 gaps are two refreshes
        self.assertAlmostEqual(fps.get_rate_low(now), 30.0, places=3)
        self.assertAlmostEqual(fps.get_rate_low(now, 0.2), 60.0, places=3)

    def test_an_output_is_judged_by_its_lows(self):
        for missed, verdict in ((0, Verdict.GREEN), (200, Verdict.GREEN), (50, Verdict.AMBER), (10, Verdict.RED)):
            with self.subTest(missed=missed):
                fps = FPS()
                now = self.feed(fps, self.stamps(missed))
                self.assertEqual(output_verdict(fps, now, 0.0, 60.0)[0], verdict)

    def test_a_steady_rate_under_its_target_is_red_and_one_above_is_green(self):
        fps = FPS()
        now = self.feed(fps, [i / 60.0 for i in range(1200)])
        self.assertEqual(output_verdict(fps, now, 0.0, 120.0), (Verdict.RED, '5% low 60 fps of 120'))
        self.assertEqual(output_verdict(fps, now, 0.0, 32.0), (Verdict.GREEN, ''))

    def test_an_amber_output_names_its_1_percent_low(self):
        fps = FPS()
        now = self.feed(fps, self.stamps(50))
        verdict, reason = output_verdict(fps, now, 0.0, 60.0)
        self.assertEqual(verdict, Verdict.AMBER)
        self.assertRegex(reason, r'^1% low \d+ fps of 60$')

    def test_an_output_is_grey_for_10_s_and_without_a_target(self):
        fps = FPS()
        now = self.feed(fps, [i / 10.0 for i in range(100)])
        self.assertEqual(output_verdict(fps, now, None, 60.0)[0], Verdict.GREY)
        self.assertEqual(output_verdict(fps, now, now - 9.9, 60.0)[0], Verdict.GREY)
        self.assertEqual(output_verdict(fps, now, now - 10.0, 60.0)[0], Verdict.RED)
        self.assertEqual(output_verdict(fps, now, now - 10.0, 0.0)[0], Verdict.GREY)


if __name__ == '__main__':
    unittest.main()
