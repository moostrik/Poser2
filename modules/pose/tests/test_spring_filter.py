"""Tests for the array spring filter and the spring follower node: critical damping, counted in time."""

import math
import unittest

import numpy as np

from modules.pose.features import AngleMotion
from modules.pose.nodes import SpringFollower, SpringFollowerSettings
from modules.pose.nodes._utils.array_spring_filter import AngleSpringFilter, PointSpringFilter, SpringFilter

from ._builders import frame

FOLLOW = 0.1                # s


def _step(rate: float, seconds: float, follow_time: float = FOLLOW) -> float:
    """A value at rest on 0.0 whose target steps to 1.0: where it is ``seconds`` later, ticked at ``rate``."""
    spring = SpringFilter(1, follow_time)
    spring(np.array([0.0]), 0.0)
    out = 0.0
    for i in range(1, round(seconds * rate) + 1):
        out = float(spring(np.array([1.0]), i / rate)[0])
    return out


class SpringFilterTest(unittest.TestCase):
    def test_first_target_is_taken_as_it_is(self) -> None:
        spring = SpringFilter(2, FOLLOW)
        np.testing.assert_allclose(spring(np.array([0.3, np.nan]), 5.0), [0.3, np.nan])

    def test_same_value_after_the_same_time_at_60_and_at_120_ticks_a_second(self) -> None:
        for seconds in (0.05, 0.1, 0.25, 1.0):
            with self.subTest(seconds=seconds):
                self.assertAlmostEqual(_step(60.0, seconds), _step(120.0, seconds), places=9)

    def test_a_step_is_covered_for_59_percent_after_the_follow_time(self) -> None:
        self.assertAlmostEqual(_step(120.0, FOLLOW), 1.0 - 3.0 * math.exp(-2.0), places=9)       # 0.594
        self.assertAlmostEqual(_step(120.0, 2.0 * FOLLOW), 1.0 - 5.0 * math.exp(-4.0), places=9)  # 0.908

    def test_a_step_is_followed_without_overshoot(self) -> None:
        spring = SpringFilter(1, FOLLOW)
        spring(np.array([0.0]), 0.0)
        previous = 0.0
        for i in range(1, 240):
            out = float(spring(np.array([1.0]), i / 120.0)[0])
            self.assertGreaterEqual(out, previous)
            self.assertLessEqual(out, 1.0)
            previous = out
        self.assertAlmostEqual(previous, 1.0, places=6)

    def test_it_runs_the_follow_time_behind_a_steadily_changing_target(self) -> None:
        for rate in (60.0, 120.0):
            with self.subTest(rate=rate):
                spring, speed, out = SpringFilter(1, FOLLOW), 2.0, 0.0
                for i in range(int(3 * rate)):
                    out = float(spring(np.array([speed * i / rate]), i / rate)[0])
                target = speed * (int(3 * rate) - 1) / rate
                self.assertAlmostEqual((target - out) / speed, FOLLOW, delta=0.5 / rate)     # the target is sampled per tick

    def test_follow_time_zero_follows_at_once(self) -> None:
        spring = SpringFilter(1, 0.0)
        spring(np.array([0.0]), 0.0)
        self.assertEqual(float(spring(np.array([1.0]), 0.01)[0]), 1.0)

    def test_a_missing_target_is_missing_and_the_value_starts_again_at_rest(self) -> None:
        spring = SpringFilter(2, FOLLOW)
        for i in range(10):
            spring(np.array([i * 0.1, 0.5]), i / 60.0)                  # the first value on the move
        out = spring(np.array([np.nan, 0.5]), 10 / 60.0)
        self.assertTrue(np.isnan(out[0]))
        self.assertAlmostEqual(float(out[1]), 0.5)
        np.testing.assert_allclose(spring(np.array([0.2, 0.5]), 11 / 60.0), [0.2, 0.5])
        np.testing.assert_allclose(spring(np.array([0.2, 0.5]), 12 / 60.0), [0.2, 0.5])     # at rest: no speed kept

    def test_values_stay_in_the_clamp_range(self) -> None:
        spring = SpringFilter(1, FOLLOW, clamp_range=(0.0, 1.0))
        spring(np.array([0.5]), 0.0)
        for i in range(1, 6):
            spring(np.array([1.0]), i / 60.0)                           # gathers speed upward
        low = min(float(spring(np.array([0.0]), i / 60.0)[0]) for i in range(6, 120))
        self.assertGreaterEqual(low, 0.0)

    def test_reset_forgets_every_value(self) -> None:
        spring = SpringFilter(1, FOLLOW)
        spring(np.array([0.0]), 0.0)
        spring.reset()
        self.assertEqual(float(spring(np.array([1.0]), 0.01)[0]), 1.0)

    def test_an_angle_follows_the_short_way_round(self) -> None:
        spring = AngleSpringFilter(1, FOLLOW)
        spring(np.array([math.pi - 0.1]), 0.0)
        out = float(spring(np.array([-math.pi + 0.1]), FOLLOW)[0])      # 0.2 rad on, through ±π
        self.assertTrue(out > math.pi - 0.1 or out < -math.pi + 0.1)

    def test_a_point_with_a_missing_coordinate_is_missing(self) -> None:
        spring = PointSpringFilter(2, FOLLOW)
        out = spring(np.array([[0.1, 0.2], [0.3, np.nan]]), 0.0)
        self.assertEqual(out.shape, (2, 2))
        np.testing.assert_allclose(out[0], [0.1, 0.2])
        self.assertTrue(np.all(np.isnan(out[1])))


class SpringFollowerTest(unittest.TestCase):
    @staticmethod
    def _run(rate: float, seconds: float, settings: SpringFollowerSettings) -> float:
        node = SpringFollower(settings, AngleMotion)
        node.process(frame(t=0.0, features={AngleMotion: AngleMotion.from_value(0.0)}))
        out = 0.0
        for i in range(1, round(seconds * rate) + 1):
            out = node.process(frame(t=i / rate, features={AngleMotion: AngleMotion.from_value(1.0)}))[AngleMotion].value
        return out

    def test_follow_time_is_in_ms_and_holds_at_any_tick_rate(self) -> None:
        settings = SpringFollowerSettings()
        settings.follow_time = 100.0
        self.assertAlmostEqual(self._run(60.0, 0.1, settings), 1.0 - 3.0 * math.exp(-2.0), places=5)
        self.assertAlmostEqual(self._run(60.0, 0.5, settings), self._run(120.0, 0.5, settings), places=6)

    def test_follow_time_is_read_live(self) -> None:
        settings = SpringFollowerSettings()
        slow = self._run(60.0, 0.1, settings)
        settings.follow_time = 20.0
        self.assertGreater(self._run(60.0, 0.1, settings), slow)

    def test_a_missing_value_stays_missing_with_score_zero(self) -> None:
        node = SpringFollower(SpringFollowerSettings(), AngleMotion)
        node.process(frame(t=0.0, features={AngleMotion: AngleMotion.from_value(0.5)}))
        out = node.process(frame(t=0.02, features={}))[AngleMotion]
        self.assertTrue(np.all(np.isnan(out.values)))
        self.assertTrue(np.all(out.scores == 0.0))
        ok, err = out.validate()
        self.assertTrue(ok, err)


if __name__ == "__main__":
    unittest.main()
