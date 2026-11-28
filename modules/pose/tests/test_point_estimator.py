"""Tests for the point estimator node: the frame contract, missing points and live settings."""

import math
import unittest

import numpy as np

from modules.pose.features import BBox, ImagePoints2D, ImagePointVelocity2D, PointLandmark, Points2D
from modules.pose.frame import Frame
from modules.pose.nodes import Adaptation, PointEstimator, PointEstimatorSettings
from modules.utils import Rect

from ._builders import frame, points

P = PointLandmark
RATE = 25.0
WHOLE = Rect(0.0, 0.0, 1.0, 1.0)        # a box that is the image: the points' box coordinates are the image's
ESTIMATED = (Points2D, ImagePoints2D, ImagePointVelocity2D)


def _pose(i: int, coords: dict[PointLandmark, tuple[float, float]], scores: dict[PointLandmark, float] | None = None,
          box: Rect | None = WHOLE) -> Frame:
    features: dict = {Points2D: points(coords, scores)}
    if box is not None:
        features[BBox] = BBox.from_rect(box)
    return frame(t=i / RATE, features=features)


class PointEstimatorTest(unittest.TestCase):
    def test_output_is_a_contract_valid_frame_with_the_estimates_score(self) -> None:
        # A first measurement: the presence is the confidence, the certainty just under 1.
        node = PointEstimator(PointEstimatorSettings())
        out = node.process(_pose(0, {P.nose: (0.5, 0.2), P.left_wrist: (0.3, 0.7)}, {P.nose: 0.9, P.left_wrist: 0.6}))
        for feature in ESTIMATED:
            ok, err = out[feature].validate()
            self.assertTrue(ok, err)
            self.assertAlmostEqual(out[feature].get_score(P.nose), 0.9, delta=0.02)
            self.assertLess(out[feature].get_score(P.nose), 0.9)
            self.assertAlmostEqual(out[feature].get_score(P.left_wrist), 0.6, delta=0.02)
        self.assertAlmostEqual(out[Points2D].get_x(P.left_wrist), 0.3, places=6)

    def test_score_is_steady_where_the_confidence_flutters(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        scores: list[float] = []
        for i in range(100):
            out = node.process(_pose(i, {P.nose: (0.5, 0.2)}, {P.nose: 1.0 if i % 2 else 0.6}))
            scores.append(out[Points2D].get_score(P.nose))
        self.assertLess(max(scores[50:]) - min(scores[50:]), 0.1)        # the confidence itself steps 0.4
        self.assertAlmostEqual(float(np.mean(scores[50:])), 0.8, delta=0.03)

    def test_points_are_estimated_in_the_image_and_set_back_in_the_frames_box(self) -> None:
        # A point that stands still in the image while its box moves and grows: in the box it moves, in the
        # image it does not. The estimate stays still, with no velocity, and Points2D in the frame's own box
        # gives the same image point back.
        node = PointEstimator(PointEstimatorSettings())
        still = (0.5, 0.4)
        out, box = None, WHOLE
        for i in range(100):
            box = Rect(0.2 + 0.002 * i, 0.1, 0.3 + 0.001 * i, 0.6)
            in_box = ((still[0] - box.x) / box.width, (still[1] - box.y) / box.height)
            out = node.process(_pose(i, {P.nose: in_box}, box=box))
            np.testing.assert_allclose(out[ImagePoints2D][P.nose], still, atol=1e-5)
        assert out is not None
        np.testing.assert_allclose(out[ImagePointVelocity2D][P.nose], [0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(out[Points2D].to_image(box)[P.nose], out[ImagePoints2D][P.nose], atol=1e-5)

    def test_velocity_is_in_image_sizes_per_second(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        box = Rect(0.2, 0.1, 0.4, 0.8)
        out = None
        for i in range(150):
            out = node.process(_pose(i, {P.nose: (0.2 + 0.004 * i, 0.5)}, box=box))
        assert out is not None
        # 0.004 of the box a frame, the box 0.4 of the image wide, 25 frames a second
        np.testing.assert_allclose(out[ImagePointVelocity2D][P.nose], [0.004 * 0.4 * RATE, 0.0], atol=1e-4)

    def test_pose_without_a_box_measures_no_point(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        for i in range(10):
            node.process(_pose(i, {P.nose: (0.5, 0.2)}))
        out = node.process(_pose(10, {P.nose: (0.5, 0.2)}, box=None))
        self.assertEqual(out[Points2D].valid_count, 0)
        self.assertTrue(np.all(out[Points2D].scores == 0.0))
        np.testing.assert_allclose(out[ImagePoints2D][P.nose], [0.5, 0.2], atol=1e-5)    # the state, predicted
        back = node.process(_pose(11, {P.nose: (0.5, 0.2)}))             # the state went on
        self.assertAlmostEqual(float(back[ImagePoints2D][P.nose][0]), 0.5, places=5)

    def test_pose_without_a_box_before_any_state_has_every_point_missing(self) -> None:
        out = PointEstimator(PointEstimatorSettings()).process(_pose(0, {P.nose: (0.5, 0.2)}, box=None))
        for feature in ESTIMATED:
            self.assertEqual(out[feature].valid_count, 0, feature.__name__)
            self.assertTrue(np.all(out[feature].scores == 0.0))

    def test_follows_a_moving_point(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        out = None
        for i in range(100):
            out = node.process(_pose(i, {P.nose: (0.2 + 0.004 * i, 0.5)}))
        assert out is not None
        self.assertAlmostEqual(out[Points2D].get_x(P.nose), 0.2 + 0.004 * 99, places=4)
        self.assertAlmostEqual(out[Points2D].get_y(P.nose), 0.5, places=5)

    def test_point_not_measured_is_nan_on_the_frame_and_predicted_in_the_state(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        out = None
        for i in range(50):
            out = node.process(_pose(i, {P.nose: (0.2 + 0.004 * i, 0.5), P.left_wrist: (0.3, 0.7)}))
        assert out is not None
        before = out[ImagePoints2D].get_score(P.nose)
        gone = node.process(_pose(50, {P.left_wrist: (0.3, 0.7)}))
        self.assertTrue(np.all(np.isnan(gone[Points2D][P.nose])))        # the analysis gets no prediction
        self.assertEqual(gone[Points2D].get_score(P.nose), 0.0)
        np.testing.assert_allclose(gone[ImagePoints2D][P.nose], [0.2 + 0.004 * 50, 0.5], atol=1e-4)
        np.testing.assert_allclose(gone[ImagePointVelocity2D][P.nose], [0.004 * RATE, 0.0], atol=1e-3)
        for feature in (ImagePoints2D, ImagePointVelocity2D):
            self.assertGreater(gone[feature].get_score(P.nose), 0.0)
            self.assertLess(gone[feature].get_score(P.nose), before)     # less sure than when measured
        for feature in ESTIMATED:
            self.assertFalse(np.any(np.isnan(gone[feature][P.left_wrist])))
            ok, err = gone[feature].validate()
            self.assertTrue(ok, err)
        back = node.process(_pose(51, {P.nose: (0.2 + 0.004 * 51, 0.5), P.left_wrist: (0.3, 0.7)}))
        self.assertAlmostEqual(back[Points2D].get_x(P.nose), 0.2 + 0.004 * 51, places=4)     # the state went on

    def test_point_not_measured_is_lost_at_the_limit(self) -> None:
        # The state's score falls through the gap and the point is gone when it reaches 0.0; a smaller limit
        # loses it sooner, read at the next frame.
        frames: list[int] = []
        for limit in (0.05, 0.02):
            settings = PointEstimatorSettings()
            node = PointEstimator(settings)
            for i in range(50):
                node.process(_pose(i, {P.nose: (0.5, 0.5), P.left_wrist: (0.3, 0.7)}))
            settings.max_deviation = limit
            previous, lost = 1.0, None
            for i in range(50, 50 + int(20 * RATE)):
                out = node.process(_pose(i, {P.left_wrist: (0.3, 0.7)}))
                score = out[ImagePoints2D].get_score(P.nose)
                self.assertLessEqual(score, previous)
                previous = score
                if math.isnan(float(out[ImagePoints2D][P.nose][0])):
                    self.assertEqual(score, 0.0)
                    lost = i - 50
                    break
            assert lost is not None
            frames.append(lost)
        self.assertLess(frames[1], frames[0])

    def test_point_with_score_zero_is_missing(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        out = node.process(_pose(0, {P.nose: (0.5, 0.2)}, {P.nose: 0.0}))
        self.assertTrue(math.isnan(out[Points2D].get_x(P.nose)))
        self.assertEqual(out[Points2D].get_score(P.nose), 0.0)

    def test_settings_changed_between_frames_take_effect_on_the_next_frame(self) -> None:
        # Two nodes on the same noisy point; one gets a far higher jitter after frame 50 and from the next
        # frame on follows its measurements less.
        rng = np.random.default_rng(1)
        noise = rng.normal(0.0, 0.005, 60)
        settings = PointEstimatorSettings()
        node, reference = PointEstimator(settings), PointEstimator(PointEstimatorSettings())
        for i in range(50):
            pose = _pose(i, {P.nose: (0.5 + noise[i], 0.5)})
            a, b = node.process(pose), reference.process(pose)
            self.assertEqual(a[Points2D].get_x(P.nose), b[Points2D].get_x(P.nose))
        settings.jitter = 0.05
        step = _pose(50, {P.nose: (0.6, 0.5)})
        a, b = node.process(step), reference.process(step)
        self.assertLess(a[Points2D].get_x(P.nose), b[Points2D].get_x(P.nose))

    def test_adaptation_follows_a_sudden_move_sooner(self) -> None:
        # Still, then 0.2 of the image in 0.2 s, then still: 0.4 s later the adapting filters are on the point,
        # the plain one is still catching up. Switched on a frame, the adaptation is read on the next.
        error: dict[Adaptation, float] = {}
        for adaptation in Adaptation:
            settings = PointEstimatorSettings()
            settings.adaptation = Adaptation.OFF
            node = PointEstimator(settings)
            out = None
            for i in range(int(2.6 * RATE) + 1):
                if i == 10:
                    settings.adaptation = adaptation
                t = i / RATE
                y = 0.3 + 0.2 * min(max((t - 2.0) / 0.2, 0.0), 1.0)
                out = node.process(_pose(i, {P.nose: (0.5, y)}))
            assert out is not None
            error[adaptation] = abs(float(out[ImagePoints2D][P.nose][1]) - 0.5)
        self.assertLess(error[Adaptation.NIS], 0.2 * error[Adaptation.OFF])
        self.assertLess(error[Adaptation.BIAS], 0.2 * error[Adaptation.OFF])

    def test_nis_readout_is_written_about_once_a_second(self) -> None:
        # Still points with jitter of the size the setting says: the readout reads about 1, and twice the
        # jitter reads about 4. It is the mean over the last second, written when that second has passed.
        for ratio, expected in ((1.0, 0.94), (2.0, 3.76)):
            with self.subTest(ratio=ratio):
                rng = np.random.default_rng(5)
                settings = PointEstimatorSettings()
                settings.adaptation = Adaptation.OFF
                node = PointEstimator(settings)
                coords = {landmark: (0.3 + 0.02 * landmark, 0.5) for landmark in PointLandmark}
                readings: list[float] = []
                for i in range(int(12 * RATE)):
                    noisy = {lm: (x + rng.normal(0.0, 0.005 * ratio), y + rng.normal(0.0, 0.005 * ratio)) for lm, (x, y) in coords.items()}
                    node.process(_pose(i, noisy))
                    if i == int(0.5 * RATE):
                        self.assertEqual(settings.nis, 0.0)              # not before a second has passed
                    if not readings or readings[-1] != settings.nis:
                        readings.append(float(settings.nis))
                self.assertGreaterEqual(len(readings), 11)               # the start value and a write a second
                self.assertAlmostEqual(float(np.mean(readings[3:])), expected, delta=0.15 * expected)

    def test_reset_starts_again(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        for i in range(20):
            node.process(_pose(i, {P.nose: (0.2 + 0.004 * i, 0.5)}))
        node.reset()
        out = node.process(_pose(20, {P.nose: (0.9, 0.1)}))
        self.assertAlmostEqual(out[Points2D].get_x(P.nose), 0.9, places=6)


if __name__ == "__main__":
    unittest.main()
