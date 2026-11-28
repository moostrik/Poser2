"""Tests for the array Kalman filter: one constant-velocity filter per value, stepped with the true time."""

import unittest

import numpy as np

from modules.pose.nodes._utils.array_kalman import Kalman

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


if __name__ == "__main__":
    unittest.main()
