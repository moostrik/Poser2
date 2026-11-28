"""Tests for the array Kalman filter: one constant-velocity filter per value, stepped with the true time."""

import unittest

import numpy as np

from modules.pose.nodes._utils.array_kalman import BOX_SIZE_TIME, Kalman, PointKalman

R = 0.005 ** 2              # measurement variance
SIGMA_A = 0.1               # acceleration's standard deviation
START = 2.5 ** 2            # a new value's velocity variance


def _run(kalman: Kalman, samples: list[float], rate: float, sigma_a: float = SIGMA_A, r: float = R) -> list[float]:
    """Feed one value's samples (NaN = missing) at ``rate`` a second; the position after each."""
    out: list[float] = []
    for i, z in enumerate(samples):
        if i > 0:
            kalman.predict(1.0 / rate, sigma_a)
        kalman.update(np.array([z]), r, START)
        out.append(float(kalman.position[0]))
    return out


class KalmanTest(unittest.TestCase):
    def test_first_measurement_is_taken_as_it_is(self) -> None:
        kalman = Kalman(2)
        kalman.update(np.array([0.3, np.nan]), R, START)
        np.testing.assert_allclose(kalman.position, [0.3, np.nan])
        np.testing.assert_allclose(kalman.velocity, [0.0, np.nan])
        self.assertTrue(np.all(np.isnan(kalman.innovation)))             # nothing was expected yet

    def test_follows_a_constant_speed_without_lag_once_settled(self) -> None:
        rate, speed = 25.0, 0.4
        kalman = Kalman(1)
        ramp = [speed * i / rate for i in range(200)]
        out = _run(kalman, ramp, rate)
        self.assertAlmostEqual(out[-1], ramp[-1], places=6)
        self.assertAlmostEqual(float(kalman.velocity[0]), speed, places=5)

    def test_predicts_through_missing_values_and_comes_back_without_a_jump(self) -> None:
        rate, speed = 25.0, 0.4
        kalman = Kalman(1, reset_gap=0.25)
        ramp = [speed * i / rate for i in range(120)]
        gap = range(100, 104)                                            # 0.16 s without a measurement
        out = _run(kalman, [np.nan if i in gap else z for i, z in enumerate(ramp)], rate)
        for i in range(100, 120):
            self.assertAlmostEqual(out[i], ramp[i], places=5, msg=f"sample {i}")

    def test_a_missing_measurement_leaves_innovation_and_gain_empty(self) -> None:
        kalman = Kalman(1)
        _run(kalman, [0.0, 0.01, np.nan], 25.0)
        self.assertTrue(np.isnan(kalman.innovation[0]))
        self.assertTrue(np.isnan(kalman.innovation_variance[0]))
        self.assertTrue(np.isnan(kalman.gain[0]))

    def test_resets_after_the_gap(self) -> None:
        rate = 25.0
        kalman = Kalman(1, reset_gap=0.25)
        moving = [0.4 * i / rate for i in range(50)]
        out = _run(kalman, moving + [np.nan] * 6, rate)                  # 0.24 s: still predicting
        self.assertFalse(np.isnan(out[-1]))
        kalman.predict(1.0 / rate, SIGMA_A)                              # 0.28 s: past the gap
        self.assertTrue(np.isnan(kalman.position[0]))
        kalman.update(np.array([5.0]), R, START)                         # starts again where it is seen, at rest
        self.assertEqual(float(kalman.position[0]), 5.0)
        self.assertEqual(float(kalman.velocity[0]), 0.0)

    def test_values_are_independent(self) -> None:
        kalman = Kalman(3)
        for i in range(60):
            if i > 0:
                kalman.predict(0.04, SIGMA_A)
            kalman.update(np.array([0.1, 0.02 * i, np.nan]), R, START)
        np.testing.assert_allclose(kalman.position[:2], [0.1, 0.02 * 59], atol=1e-6)
        self.assertTrue(np.isnan(kalman.position[2]))

    def test_same_settled_result_at_25_and_at_50_values_a_second(self) -> None:
        # A constant acceleration, which a constant-velocity filter follows with a steady lag: the lag and the
        # velocity are the same at both rates, since the filter steps with the time between the stamps. The lag
        # is the same to first order only (6.5 % apart here): Q is the piecewise-constant acceleration's.
        acceleration, seconds = 0.05, 20.0
        lag: dict[float, float] = {}
        velocity: dict[float, float] = {}
        for rate in (25.0, 50.0):
            kalman = Kalman(1)
            times = np.arange(int(seconds * rate)) / rate
            truth = 0.5 * acceleration * times ** 2
            out = _run(kalman, list(truth), rate)
            lag[rate] = float(truth[-1]) - out[-1]
            velocity[rate] = float(kalman.velocity[0])
        self.assertGreater(lag[25.0], 0.0)
        self.assertAlmostEqual(lag[50.0] / lag[25.0], 1.0, delta=0.10)
        self.assertAlmostEqual(velocity[50.0] / velocity[25.0], 1.0, delta=0.01)

    def test_a_larger_measurement_variance_lowers_the_gain(self) -> None:
        gains: list[float] = []
        for r in (R, 4.0 * R):
            kalman = Kalman(1)
            _run(kalman, [0.0] * 100, 25.0, r=r)
            gains.append(float(kalman.gain[0]))
        self.assertLess(gains[1], gains[0])

    def test_reset_forgets_every_state(self) -> None:
        kalman = Kalman(2)
        kalman.update(np.array([0.3, 0.4]), R, START)
        kalman.reset()
        self.assertTrue(np.all(np.isnan(kalman.position)))


BOX = np.array([0.2, 0.6])          # a box's width and height, in image units


def _still(points: PointKalman, frames: int, rate: float = 25.0, score: float = 1.0, box: np.ndarray = BOX) -> None:
    """One point standing still at the image's middle for ``frames`` frames."""
    for i in range(frames):
        points.update(np.array([[0.5, 0.5]]), np.array([score]), box, i / rate)


class PointKalmanTest(unittest.TestCase):
    def test_noise_is_counted_in_the_box(self) -> None:
        # The same motion in a box twice the size, seen from twice as near: every length doubles, and so does
        # what the filter makes of it. A fixed noise in image units would not scale.
        rng = np.random.default_rng(3)
        noise = rng.normal(0.0, 0.005, (150, 2))
        out: list[np.ndarray] = []
        for scale in (1.0, 2.0):
            points = PointKalman(1)
            for i in range(150):
                z = (np.array([0.1 + 0.001 * i, 0.3]) + noise[i] * BOX) * scale
                points.update(z[np.newaxis, :], np.array([1.0]), BOX * scale, i / 25.0)
            out.append(points.position[0] / scale)
        np.testing.assert_allclose(out[0], out[1], atol=1e-9)

    def test_the_gain_does_not_depend_on_the_box(self) -> None:
        # The measurement noise and the expected acceleration are both counted in the box, so a larger box
        # raises both alike and the gain stays what it is, at the start and settled.
        gains: list[list[float]] = []
        for box in (BOX, 2.0 * BOX):
            points = PointKalman(1)
            _still(points, 2, box=box)
            first = float(points.gain[0, 0])
            _still(points, 100, box=box)
            gains.append([first, float(points.gain[0, 0])])
        np.testing.assert_allclose(gains[0], gains[1], rtol=1e-9)

    def test_a_lower_score_lowers_the_gain(self) -> None:
        gains: list[float] = []
        for score in (1.0, 0.25):
            points = PointKalman(1)
            _still(points, 100, score=score)
            gains.append(float(points.gain[0, 0]))
        self.assertLess(gains[1], gains[0])

    def test_box_size_is_low_passed(self) -> None:
        points = PointKalman(1)
        _still(points, 1)
        np.testing.assert_allclose(points.size, BOX)                     # the first box as it is
        points.update(np.array([[0.5, 0.5]]), np.array([1.0]), 2.0 * BOX, BOX_SIZE_TIME)
        np.testing.assert_allclose(points.size, BOX * (1.0 + (1.0 - np.exp(-1.0))))    # one time constant on

    def test_point_without_score_and_frame_without_box_are_missing(self) -> None:
        points = PointKalman(2)
        z = np.array([[0.5, 0.5], [0.3, 0.3]])
        points.update(z, np.array([1.0, 0.0]), BOX, 0.0)
        self.assertFalse(np.any(np.isnan(points.position[0])))
        self.assertTrue(np.all(np.isnan(points.position[1])))
        points.update(z, np.array([1.0, 1.0]), np.array([np.nan, np.nan]), 0.04)
        self.assertTrue(np.all(np.isnan(points.gain)))                   # nothing was measured
        self.assertTrue(np.all(np.isnan(points.position[1])))


if __name__ == "__main__":
    unittest.main()
