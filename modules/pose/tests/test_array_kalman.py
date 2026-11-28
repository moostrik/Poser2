"""Tests for the array Kalman filter: one constant-velocity filter per value, stepped with the true time."""

import unittest

import numpy as np

from modules.pose.nodes._utils.array_kalman import BOX_SIZE_TIME, Adaptation, Kalman, PointKalman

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
        kalman = Kalman(1)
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

    def test_a_state_lives_until_it_is_cleared_and_its_variance_grows_meanwhile(self) -> None:
        rate = 25.0
        kalman = Kalman(2)
        for i in range(50):
            if i > 0:
                kalman.predict(1.0 / rate, SIGMA_A)
            kalman.update(np.array([0.4 * i / rate, 0.1]), R, START)
        settled = kalman.position_variance.copy()
        for _ in range(250):                                             # 10 s without a measurement
            kalman.predict(1.0 / rate, SIGMA_A)
        self.assertFalse(np.any(np.isnan(kalman.position)))              # still predicting
        self.assertTrue(np.all(kalman.position_variance > settled))
        kalman.clear(np.array([True, False]))
        self.assertTrue(np.isnan(kalman.position[0]))
        self.assertTrue(np.isnan(kalman.position_variance[0]))
        self.assertFalse(np.isnan(kalman.position[1]))
        kalman.update(np.array([5.0, 0.1]), R, START)                    # starts again where it is seen, at rest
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


def _gap_until_lost(points: PointKalman, start: int, rate: float = 25.0) -> tuple[float, list[float]]:
    """Frames without a measurement from frame ``start`` on, until the point is lost: the seconds it took and
    its score on every frame of the gap."""
    scores: list[float] = []
    for i in range(start, start + int(20 * rate)):
        points.update(np.array([[np.nan, np.nan]]), np.array([0.0]), BOX, i / rate)
        scores.append(float(points.score[0]))
        if np.isnan(points.position[0, 0]):
            return (i - start + 1) / rate, scores
    raise AssertionError("the point was never lost")


class PointScoreTest(unittest.TestCase):
    """A point's score: its presence, the low-passed confidence, times its certainty, 0.0 at the limit."""

    def test_full_confidence_gives_a_high_steady_score_and_a_low_one_a_lower(self) -> None:
        rng = np.random.default_rng(11)
        settled: dict[float, list[float]] = {}
        for confidence in (1.0, 0.4):
            points = PointKalman(1)
            scores: list[float] = []
            for i in range(100):
                z = np.array([[0.5, 0.5]]) + rng.normal(0.0, JITTER, (1, 2)) * BOX
                points.update(z, np.array([confidence]), BOX, i / 25.0)
                scores.append(float(points.score[0]))
            settled[confidence] = scores[25:]
        self.assertGreater(min(settled[1.0]), 0.95)
        self.assertLess(max(settled[1.0]) - min(settled[1.0]), 0.01)     # steady
        self.assertLess(max(settled[0.4]), 0.45)
        self.assertGreater(min(settled[0.4]), 0.35)

    def test_presence_is_the_confidence_low_passed(self) -> None:
        # A confidence that flutters between 0.5 and 1.0 every frame: the score stays near its mean.
        points = PointKalman(1)
        scores: list[float] = []
        for i in range(100):
            points.update(np.array([[0.5, 0.5]]), np.array([1.0 if i % 2 else 0.5]), BOX, i / 25.0)
            scores.append(float(points.presence[0]))
        self.assertLess(max(scores[50:]) - min(scores[50:]), 0.12)       # the confidence itself steps 0.5
        self.assertAlmostEqual(float(np.mean(scores[50:])), 0.75, delta=0.03)

    def test_score_falls_through_a_gap_to_zero_at_the_limit(self) -> None:
        points = PointKalman(1)
        _still(points, 50)
        before = float(points.score[0])
        seconds, scores = _gap_until_lost(points, 50)
        self.assertTrue(all(b <= a for a, b in zip([before] + scores, scores)))      # never rises
        self.assertLess(scores[-2], 0.5 * before)                        # low before it goes
        self.assertEqual(scores[-1], 0.0)
        self.assertEqual(float(points.certainty[0]), 0.0)
        self.assertEqual(float(points.presence[0]), 0.0)
        self.assertGreater(seconds, 1.0)                                 # a still point is kept for seconds
        points.update(np.array([[0.3, 0.3]]), np.array([1.0]), BOX, 100.0)
        np.testing.assert_allclose(points.position[0], [0.3, 0.3])       # starts again where it is seen

    def test_a_point_that_moved_is_lost_sooner(self) -> None:
        lost: dict[str, float] = {}
        for name, speed in (("still", 0.0), ("moved", 1.5)):             # box heights a second
            points = PointKalman(1, adaptation=Adaptation.NIS)
            for i in range(75):
                t = i / 25.0
                y = 0.2 + speed * BOX[1] * max(t - 2.6, 0.0)             # starts to move 0.4 s before the gap
                points.update(np.array([[0.5, y]]), np.array([1.0]), BOX, t)
            lost[name], _ = _gap_until_lost(points, 75)
        self.assertLess(lost["moved"], 0.5 * lost["still"])

    def test_a_smaller_limit_loses_a_point_sooner(self) -> None:
        lost: list[float] = []
        for limit in (0.05, 0.02):
            points = PointKalman(1, max_deviation=limit)
            _still(points, 50)
            lost.append(_gap_until_lost(points, 50)[0])
        self.assertLess(lost[1], lost[0])


JITTER = 0.005                      # the default: a still player's jitter as a fraction of the box
REST, MOTION = 0.1, 5.0             # the default levels
RATE = 25.0


class Move:
    """One point, still with jitter of the expected size, that moves 0.3 of the box's height in 0.2 s from
    ``START`` on and stands still again; what the filter made of it, per frame."""
    START, SECONDS = 2.0, 0.2

    def __init__(self, adaptation: Adaptation, rate: float = RATE, seconds: float = 6.0) -> None:
        rng = np.random.default_rng(7)
        self.rate = rate
        self.kalman = PointKalman(1, adaptation=adaptation)
        self.level: list[float] = []
        self.error: list[float] = []                # in box heights
        for i in range(int(seconds * rate)):
            t = i / rate
            truth = 0.5 + 0.3 * BOX[1] * float(np.clip((t - self.START) / self.SECONDS, 0.0, 1.0))
            z = np.array([[0.5, truth]]) + rng.normal(0.0, JITTER, (1, 2)) * BOX
            self.kalman.update(z, np.ones(1), BOX, t)
            self.level.append(float(self.kalman.level[0]))
            self.error.append(abs(float(self.kalman.position[0, 1]) - truth) / float(BOX[1]))

    def at(self, seconds: float) -> int:
        return int(seconds * self.rate)


def _still_points(adaptation: Adaptation, ratio: float = 1.0, rate: float = RATE, seeds: int = 5, seconds: float = 10.0,
                  points: int = 17) -> tuple[np.ndarray, float]:
    """Still points with zero-mean jitter ``ratio`` times the ``jitter`` setting: their levels (frames, points)
    over ``seeds`` runs and the mean NIS of the updates, both after the first 2 s."""
    levels: list[np.ndarray] = []
    nis: list[float] = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        kalman = PointKalman(points, adaptation=adaptation)
        for i in range(int(seconds * rate)):
            z = 0.5 + rng.normal(0.0, JITTER * ratio, (points, 2)) * BOX
            kalman.update(z, np.ones(points), BOX, i / rate)
            if i >= int(2.0 * rate):
                levels.append(kalman.level)
                nis.append(kalman.innovation_nis)
    return np.array(levels), float(np.mean(nis))


def _raised(levels: np.ndarray) -> float:
    """The share of the time a point's level is above twice the rest level."""
    return float(np.mean(levels > 2.0 * REST))


class AdaptationTest(unittest.TestCase):
    def test_off_holds_the_rest_level(self) -> None:
        move = Move(Adaptation.OFF)
        self.assertEqual(set(move.level), {REST})

    def test_nis_and_bias_rise_on_a_sudden_move(self) -> None:
        plain = Move(Adaptation.OFF)
        for adaptation in (Adaptation.NIS, Adaptation.BIAS):
            with self.subTest(adaptation=adaptation.name):
                move = Move(adaptation)
                self.assertAlmostEqual(move.level[move.at(1.9)], REST, places=6)
                self.assertGreater(max(move.level[move.at(2.0):move.at(2.4)]), 0.9 * MOTION)
                # and the filter is back on the point sooner: 0.4 s after the move, a tenth of the plain filter's error
                self.assertLess(move.error[move.at(2.6)], 0.1 * plain.error[plain.at(2.6)])

    def test_both_rules_return_to_the_rest_level_at_rest(self) -> None:
        # 2 s after the move ends the level is within 5 % of the rest level, at 25 and at 50 a second
        # (measured: NIS 0.103, BIAS 0.101 at both rates).
        for adaptation in (Adaptation.NIS, Adaptation.BIAS):
            for rate in (25.0, 50.0):
                with self.subTest(adaptation=adaptation.name, rate=rate):
                    move = Move(adaptation, rate)
                    self.assertLess(move.level[move.at(4.2)], 1.05 * REST)

    def test_both_rules_stay_at_the_rest_level_on_jitter_of_the_expected_size(self) -> None:
        # Measured over 20 seeds: above twice the rest level 0.3 % of the time for NIS at 25 a second, 0.0 %
        # for NIS at 50 and for BIAS at both.
        for adaptation in (Adaptation.NIS, Adaptation.BIAS):
            for rate in (25.0, 50.0):
                with self.subTest(adaptation=adaptation.name, rate=rate):
                    levels, _ = _still_points(adaptation, rate=rate)
                    self.assertLess(_raised(levels), 0.01)
                    self.assertLess(float(np.exp(np.mean(np.log(levels)))), 1.05 * REST)

    def test_neither_rule_is_immune_to_a_jitter_setting_that_is_too_low(self) -> None:
        # Real jitter 1.5 and 2 times the setting, 25 a second, share of the time above twice the rest level.
        # Measured over 20 seeds: NIS 56 % and 98 %, BIAS 2 % and 18 %. NIS takes a wrong setting for motion
        # far sooner than BIAS does; BIAS is not free of it either.
        nis_15, _ = _still_points(Adaptation.NIS, 1.5)
        nis_20, _ = _still_points(Adaptation.NIS, 2.0)
        bias_15, _ = _still_points(Adaptation.BIAS, 1.5)
        bias_20, _ = _still_points(Adaptation.BIAS, 2.0)
        self.assertGreater(_raised(nis_15), 0.3)
        self.assertGreater(_raised(nis_20), 0.9)
        self.assertLess(_raised(bias_15), 0.1)
        self.assertGreater(_raised(bias_20), 0.05)
        self.assertLess(_raised(bias_20), 0.4)

    def test_innovation_nis_reads_the_jitter_against_its_setting(self) -> None:
        # With the plain filter the mean NIS on still points is about the square of real jitter over the
        # setting, a little under it since the filter's own uncertainty counts too (measured 0.94, 2.11, 3.76).
        for ratio in (1.0, 1.5, 2.0):
            with self.subTest(ratio=ratio):
                _, nis = _still_points(Adaptation.OFF, ratio)
                self.assertAlmostEqual(nis / ratio ** 2, 0.94, delta=0.05)

    def test_level_is_kept_per_point(self) -> None:
        kalman = PointKalman(2, adaptation=Adaptation.BIAS)
        for i in range(int(3.0 * RATE)):
            t = i / RATE
            moved = 0.5 + 0.3 * BOX[1] * float(np.clip((t - 2.0) / 0.2, 0.0, 1.0))
            kalman.update(np.array([[0.5, moved], [0.3, 0.3]]), np.ones(2), BOX, t)
            if t == 2.2:
                self.assertGreater(kalman.level[0], 10.0 * REST)
                self.assertAlmostEqual(float(kalman.level[1]), REST, places=6)

    def test_missing_measurement_holds_the_level(self) -> None:
        kalman = PointKalman(1, adaptation=Adaptation.BIAS)
        t = 0.0
        for i in range(int(2.2 * RATE)):
            t = i / RATE
            moved = 0.5 + 0.3 * BOX[1] * float(np.clip((t - 2.0) / 0.2, 0.0, 1.0))
            kalman.update(np.array([[0.5, moved]]), np.ones(1), BOX, t)
        raised = float(kalman.level[0])
        self.assertGreater(raised, 10.0 * REST)
        for i in range(1, 4):                                            # 0.12 s, inside the reset gap
            kalman.update(np.array([[np.nan, np.nan]]), np.zeros(1), BOX, t + i / RATE)
            self.assertEqual(float(kalman.level[0]), raised)

    def test_a_point_that_starts_again_starts_at_the_rest_level(self) -> None:
        kalman = PointKalman(1, adaptation=Adaptation.BIAS)
        t = 0.0
        for i in range(int(2.2 * RATE)):
            t = i / RATE
            moved = 0.5 + 0.3 * BOX[1] * float(np.clip((t - 2.0) / 0.2, 0.0, 1.0))
            kalman.update(np.array([[0.5, moved]]), np.ones(1), BOX, t)
        for i in range(1, 10):                                           # 0.36 s: past the reset gap
            kalman.update(np.array([[np.nan, np.nan]]), np.zeros(1), BOX, t + i / RATE)
        self.assertAlmostEqual(float(kalman.level[0]), REST, places=9)

    def test_level_stays_between_the_settings(self) -> None:
        move = Move(Adaptation.BIAS, seconds=2.3)
        self.assertGreater(float(move.kalman.level[0]), 1.0)
        move.kalman.motion_level = 1.0
        move.kalman.update(np.array([[0.5, 0.5 + 0.3 * BOX[1]]]), np.ones(1), BOX, 2.3)
        self.assertLessEqual(float(move.kalman.level[0]), 1.0)


if __name__ == "__main__":
    unittest.main()
