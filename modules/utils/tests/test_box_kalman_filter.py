"""BoxKalmanFilter: a box moving at constant speed, measured at its capture times, is predicted to a later time; half
or twice the time step gives half or twice the motion; a prediction leaves the state as it was; the noise is counted
in the box's size, so the gain is the same for a box near and far; the filter steps by time, so it gives the same
at 25 and at 50 boxes a second."""

import math
import unittest

import numpy as np

from modules.utils import BoxKalmanFilter

JITTER: float = 0.005
LEVEL: float = 2.0


def box(x: float, scale: float = 1.0) -> np.ndarray:
    return np.array([x, 200.0, x + 100.0, 500.0]) * scale


class BoxKalmanFilterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.speed: float = 300.0       # pixels a second, in x
        self.filter = BoxKalmanFilter(box(100.0), 0.0, JITTER, LEVEL)
        for frame in range(1, 61):      # two seconds at 30 fps, measured at their capture times
            t: float = frame / 30.0
            self.filter.update(box(100.0 + self.speed * t), t)

    def test_a_box_at_constant_speed_is_predicted_to_a_later_time(self) -> None:
        t: float = 2.0 + 0.05
        np.testing.assert_allclose(self.filter.predict(t), box(100.0 + self.speed * t), atol=2.0)

    def test_half_or_twice_the_time_step_gives_half_or_twice_the_motion(self) -> None:
        now: float = self.filter.time
        x_now: float = self.filter.predict(now)[0]
        step: float = 1.0 / 30.0
        moved: float = self.filter.predict(now + step)[0] - x_now
        self.assertAlmostEqual(self.filter.predict(now + step / 2)[0] - x_now, moved / 2, places=6)
        self.assertAlmostEqual(self.filter.predict(now + step * 2)[0] - x_now, moved * 2, places=6)
        self.assertAlmostEqual(moved, self.speed * step, delta=0.5)

    def test_a_prediction_leaves_the_state(self) -> None:
        first: np.ndarray = self.filter.predict(3.0)
        self.filter.predict(10.0)
        np.testing.assert_allclose(self.filter.predict(3.0), first)

    def test_the_width_and_the_height_are_kept(self) -> None:
        x0, y0, x1, y1 = self.filter.predict(2.5)
        self.assertAlmostEqual(x1 - x0, 100.0, places=3)
        self.assertAlmostEqual(y1 - y0, 300.0, places=3)

    def test_a_shrinking_box_is_never_predicted_below_no_size(self) -> None:
        shrinking = BoxKalmanFilter(np.array([0.0, 0.0, 100.0, 300.0]), 0.0, JITTER, LEVEL)
        for frame in range(1, 31):      # half its width and height a second
            t: float = frame / 30.0
            shrinking.update(np.array([0.0, 0.0, 100.0 - 50.0 * t, 300.0 - 150.0 * t]), t)
        x0, y0, x1, y1 = shrinking.predict(10.0)
        self.assertEqual((x1 - x0, y1 - y0), (0.0, 0.0))


class NoiseInBoxSizesTest(unittest.TestCase):
    """`jitter` and `level` are counted in the box's size."""

    def _settled(self, scale: float, rate: float = 25.0) -> BoxKalmanFilter:
        filter = BoxKalmanFilter(box(100.0, scale), 0.0, JITTER, LEVEL)
        for frame in range(1, 101):
            filter.update(box(100.0, scale), frame / rate)
        return filter

    def test_the_gain_is_the_same_for_a_box_near_and_far(self) -> None:
        near, far = self._settled(1.0), self._settled(0.1)
        np.testing.assert_allclose(far.gain, near.gain, rtol=1e-9)
        self.assertTrue(np.all((near.gain > 0.0) & (near.gain < 1.0)))

    def test_the_same_wobble_in_box_sizes_gives_the_same_correction_in_box_sizes(self) -> None:
        corrections: list[float] = []
        for scale in (1.0, 0.1):
            filter = self._settled(scale)
            before: float = filter.predict(4.04)[0]
            filter.update(box(100.0 + 2.0, scale), 4.04)        # 0.02 of the width to the right
            corrections.append((filter.predict(4.04)[0] - before) / (100.0 * scale))
        self.assertAlmostEqual(corrections[0], corrections[1], places=9)
        self.assertGreater(corrections[0], 0.0)

    def test_a_higher_jitter_lowers_the_gain_and_a_higher_level_raises_it(self) -> None:
        def gain(jitter: float, level: float) -> float:
            filter = BoxKalmanFilter(box(100.0), 0.0, jitter, level)
            for frame in range(1, 101):
                filter.update(box(100.0), frame / 25.0)
            return float(filter.gain[0])
        self.assertLess(gain(4.0 * JITTER, LEVEL), gain(JITTER, LEVEL))
        self.assertGreater(gain(JITTER, 4.0 * LEVEL), gain(JITTER, LEVEL))

    def test_the_settings_are_read_at_each_update(self) -> None:
        filter = self._settled(1.0)
        before: float = float(filter.gain[0])
        filter.jitter = 4.0 * JITTER
        filter.update(box(100.0), 4.04)
        self.assertLess(float(filter.gain[0]), before)

    def test_nis_reads_the_jitter_against_its_setting(self) -> None:
        # A still box whose values wobble by `ratio` times the jitter set: the mean NIS is near ratio squared.
        rng = np.random.default_rng(7)
        for ratio in (0.5, 1.0, 2.0):
            with self.subTest(ratio=ratio):
                filter = BoxKalmanFilter(box(100.0), 0.0, JITTER, 0.01)
                self.assertTrue(math.isnan(filter.nis))
                readings: list[float] = []
                for frame in range(1, 2001):
                    wobble = rng.normal(0.0, ratio * JITTER, 4) * [100.0, 300.0, 100.0, 300.0]   # center x, y, width, height
                    cx, cy, w, h = np.array([150.0, 350.0, 100.0, 300.0]) + wobble
                    filter.update(np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]), frame / 25.0)
                    if frame > 100:
                        readings.append(filter.nis)
                self.assertAlmostEqual(float(np.mean(readings)) / ratio ** 2, 1.0, delta=0.1)


class RateTest(unittest.TestCase):
    def test_the_same_state_after_the_same_time_at_25_and_at_50_boxes_a_second(self) -> None:
        # A constant acceleration, which a constant-velocity filter follows with a steady lag. The filter steps
        # with the time between the stamps, so the speed is the same at both rates and the position within less
        # than the jitter. The lag itself is the same to first order only (0.0029 and 0.0038 of the width here):
        # Q is the piecewise-constant acceleration's.
        width: float = 100.0
        acceleration, seconds = LEVEL * width, 4.0      # the level's acceleration, in pixels per second squared
        lag: dict[float, float] = {}
        speed: dict[float, float] = {}
        for rate in (25.0, 50.0):
            filter = BoxKalmanFilter(box(100.0), 0.0, JITTER, LEVEL)
            t: float = 0.0
            for frame in range(1, int(seconds * rate) + 1):
                t = frame / rate
                filter.update(box(100.0 + 0.5 * acceleration * t * t), t)
            x: float = float(filter.predict(t)[0])
            lag[rate] = (100.0 + 0.5 * acceleration * t * t - x) / width
            speed[rate] = (float(filter.predict(t + 0.01)[0]) - x) / 0.01
        self.assertGreater(lag[25.0], 0.0)
        self.assertAlmostEqual(lag[50.0], lag[25.0], delta=0.5 * JITTER)
        self.assertAlmostEqual(speed[50.0] / speed[25.0], 1.0, delta=0.01)
        self.assertAlmostEqual(speed[25.0], acceleration * seconds, delta=0.02 * acceleration * seconds)


if __name__ == '__main__':
    unittest.main()
