"""Keypoints in the frame mirrored left to right."""

import unittest

import numpy as np

from modules.camera.geometry import mirror_keypoints
from modules.pose import PointLandmark


class MirrorKeypointsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.points = np.array([((i + 1) / 20, (i + 1) / 40, (i + 1) / 80) for i in range(len(PointLandmark))], dtype=np.float32)
        mirrored = mirror_keypoints(self.points)
        assert mirrored is not None
        self.mirrored: np.ndarray = mirrored

    def assert_is(self, mirrored: PointLandmark, source: PointLandmark) -> None:
        x, y, score = self.points[source]
        np.testing.assert_allclose(self.mirrored[mirrored], (1.0 - x, y, score), rtol=1e-6, err_msg=mirrored.name)

    def test_the_left_wrist_is_the_source_s_right_wrist(self) -> None:
        self.assert_is(PointLandmark.left_wrist, PointLandmark.right_wrist)

    def test_each_joint_is_its_side_s_other(self) -> None:
        for landmark in PointLandmark:
            other = landmark.name
            if other.startswith('left_'):
                other = other.replace('left_', 'right_')
            elif other.startswith('right_'):
                other = other.replace('right_', 'left_')
            self.assert_is(landmark, PointLandmark[other])

    def test_mirrored_twice_is_the_source(self) -> None:
        twice = mirror_keypoints(self.mirrored)
        assert twice is not None
        np.testing.assert_allclose(twice, self.points, rtol=1e-6)

    def test_no_keypoints_stay_none(self) -> None:
        self.assertIsNone(mirror_keypoints(None))


if __name__ == '__main__':
    unittest.main()
