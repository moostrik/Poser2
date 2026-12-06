"""Tests for the angle velocity from the points and their velocity: the chain rule against a finite difference."""

import math
import unittest

import numpy as np

from modules.pose.features import AngleLandmark, Angles, AngleVelocity, BBox, ImagePointVelocity2D, PointLandmark, Points2D
from modules.pose.frame import Frame
from modules.pose.nodes import AngleExtractor, AngleVelocityFromPointsExtractor
from modules.utils import Rect

from ._builders import frame, skeleton_coords, wrap

N = len(PointLandmark)
ASPECT = 0.75               # the box of the points, as `skeleton_coords` squeezes them
H = 1e-3                    # s, half the step of the finite difference


def _box(t: float) -> Rect:
    """A box that walks and grows evenly."""
    grow = 1.0 + 0.2 * t
    return Rect(0.2 + 0.1 * t, 0.1 + 0.05 * t, 0.3 * grow, 0.6 * grow)


def _in_box(t: float) -> np.ndarray:
    """Every limb swinging, the head turning: the points in their box (n, 2), float64."""
    coords = skeleton_coords(left_elbow=0.6 * math.sin(2.0 * t), right_elbow=0.4 * math.cos(1.5 * t),
                             left_knee=0.3 * math.sin(1.2 * t + 0.5), right_knee=0.5 * math.sin(0.8 * t))
    values = np.array([coords[lm] for lm in PointLandmark], dtype=float)
    values[PointLandmark.nose, 0] += 0.02 * math.sin(3.0 * t)
    values[PointLandmark.left_shoulder] += [0.01 * math.sin(2.5 * t), 0.01 * math.cos(1.7 * t)]
    values[PointLandmark.right_hip] += [0.015 * math.cos(2.1 * t), 0.0]
    return values


def _image(t: float) -> np.ndarray:
    box = _box(t)
    return _in_box(t) * [box.width, box.height] + [box.x, box.y]


def _pose(t: float, scores: np.ndarray | None = None, velocity: np.ndarray | None = None, box: bool = True) -> Frame:
    """The pose at ``t`` with its points in the box, their exact velocity in the image and the box."""
    scores = np.ones(N, dtype=np.float32) if scores is None else scores
    values = np.where(scores[:, np.newaxis] > 0.0, _in_box(t), np.nan).astype(np.float32)
    if velocity is None:
        velocity = (_image(t + H) - _image(t - H)) / (2.0 * H)
    velocity = np.where(scores[:, np.newaxis] > 0.0, velocity, np.nan).astype(np.float32)
    features: dict = {Points2D: Points2D(values, scores), ImagePointVelocity2D: ImagePointVelocity2D(velocity, scores.copy())}
    if box:
        features[BBox] = BBox.from_rect(_box(t))
    return frame(t=t, features=features)


def _angles(t: float) -> np.ndarray:
    points = Points2D(_in_box(t).astype(np.float64), np.ones(N, dtype=np.float32))
    return AngleExtractor(ASPECT).process(frame(t=t, features={Points2D: points}))[Angles].values.astype(float)


class AngleVelocityFromPointsTest(unittest.TestCase):
    def test_equals_the_finite_difference_of_the_angles(self) -> None:
        # The box walks and grows evenly meanwhile: that turns no angle, and the velocity in the image counted
        # in the box leaves it out.
        extractor = AngleVelocityFromPointsExtractor(ASPECT)
        for t in (0.3, 1.1, 2.4):
            with self.subTest(t=t):
                got = extractor.process(_pose(t))[AngleVelocity]
                expected = np.array([wrap(d) for d in _angles(t + H) - _angles(t - H)]) / (2.0 * H)
                self.assertEqual(got.valid_count, len(AngleLandmark))
                np.testing.assert_allclose(got.values, expected, atol=2e-3)
                self.assertGreater(float(np.max(np.abs(expected))), 0.3)        # the limbs do swing
                ok, err = got.validate()
                self.assertTrue(ok, err)

    def test_still_points_in_a_moving_box_turn_no_angle(self) -> None:
        # Points fixed in the box while the box walks: in the image every point has the box's velocity.
        extractor = AngleVelocityFromPointsExtractor(ASPECT)
        walk = np.tile([0.1, 0.05], (N, 1))
        got = extractor.process(_pose(0.0, velocity=walk))[AngleVelocity]
        np.testing.assert_allclose(got.values, 0.0, atol=1e-6)

    def test_missing_point_gives_nan_with_score_zero(self) -> None:
        extractor = AngleVelocityFromPointsExtractor(ASPECT)
        scores = np.ones(N, dtype=np.float32)
        scores[PointLandmark.left_wrist] = 0.0
        scores[PointLandmark.right_knee] = 0.5
        got = extractor.process(_pose(0.7, scores=scores))[AngleVelocity]
        self.assertTrue(math.isnan(got[AngleLandmark.left_elbow]))
        self.assertEqual(got.get_score(AngleLandmark.left_elbow), 0.0)
        self.assertFalse(math.isnan(got[AngleLandmark.right_elbow]))
        self.assertAlmostEqual(got.get_score(AngleLandmark.right_knee), 0.5, places=6)   # the lowest of its three points
        ok, err = got.validate()
        self.assertTrue(ok, err)

    def test_pose_without_box_or_velocity_has_no_angle_velocity(self) -> None:
        extractor = AngleVelocityFromPointsExtractor(ASPECT)
        self.assertEqual(extractor.process(_pose(0.7, box=False))[AngleVelocity].valid_count, 0)
        bare = frame(t=0.7, features={Points2D: _pose(0.7)[Points2D], BBox: BBox.from_rect(_box(0.7))})
        self.assertEqual(extractor.process(bare)[AngleVelocity].valid_count, 0)
        self.assertEqual(extractor.process(frame())[AngleVelocity].valid_count, 0)


if __name__ == "__main__":
    unittest.main()
