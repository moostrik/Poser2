"""Tests for the point estimator node: the frame contract, missing points and live settings."""

import math
import unittest

import numpy as np

from modules.pose.features import PointLandmark, Points2D
from modules.pose.frame import Frame
from modules.pose.nodes import PointEstimator, PointEstimatorSettings

from ._builders import frame, points

P = PointLandmark
RATE = 25.0


def _pose(i: int, coords: dict[PointLandmark, tuple[float, float]], scores: dict[PointLandmark, float] | None = None) -> Frame:
    return frame(t=i / RATE, features={Points2D: points(coords, scores)})


class PointEstimatorTest(unittest.TestCase):
    def test_output_is_a_contract_valid_frame_with_the_scores_kept(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        out = node.process(_pose(0, {P.nose: (0.5, 0.2), P.left_wrist: (0.3, 0.7)}, {P.nose: 0.9, P.left_wrist: 0.6}))
        ok, err = out[Points2D].validate()
        self.assertTrue(ok, err)
        self.assertAlmostEqual(out[Points2D].get_score(P.nose), 0.9, places=6)
        self.assertAlmostEqual(out[Points2D].get_x(P.left_wrist), 0.3, places=6)

    def test_follows_a_moving_point(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        out = None
        for i in range(100):
            out = node.process(_pose(i, {P.nose: (0.2 + 0.004 * i, 0.5)}))
        assert out is not None
        self.assertAlmostEqual(out[Points2D].get_x(P.nose), 0.2 + 0.004 * 99, places=4)
        self.assertAlmostEqual(out[Points2D].get_y(P.nose), 0.5, places=5)

    def test_missing_point_is_nan_with_score_zero_and_comes_back(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        for i in range(50):
            node.process(_pose(i, {P.nose: (0.2 + 0.004 * i, 0.5), P.left_wrist: (0.3, 0.7)}))
        gone = node.process(_pose(50, {P.left_wrist: (0.3, 0.7)}))
        self.assertTrue(math.isnan(gone[Points2D].get_x(P.nose)))
        self.assertEqual(gone[Points2D].get_score(P.nose), 0.0)
        self.assertFalse(math.isnan(gone[Points2D].get_x(P.left_wrist)))
        back = node.process(_pose(51, {P.nose: (0.2 + 0.004 * 51, 0.5), P.left_wrist: (0.3, 0.7)}))
        self.assertAlmostEqual(back[Points2D].get_x(P.nose), 0.2 + 0.004 * 51, places=4)     # the state went on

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

    def test_reset_starts_again(self) -> None:
        node = PointEstimator(PointEstimatorSettings())
        for i in range(20):
            node.process(_pose(i, {P.nose: (0.2 + 0.004 * i, 0.5)}))
        node.reset()
        out = node.process(_pose(20, {P.nose: (0.9, 0.1)}))
        self.assertAlmostEqual(out[Points2D].get_x(P.nose), 0.9, places=6)


if __name__ == "__main__":
    unittest.main()
