"""RTMPose's SimCC decode: a point at each axis's maximum, scored by the lower of the two."""

import unittest

import numpy as np

from modules.pose import decode_simcc, NUM_KEYPOINTS


class DecodeTest(unittest.TestCase):
    def test_keypoints_at_the_maxima_scored_by_the_lower(self) -> None:
        simcc_x = np.zeros((1, NUM_KEYPOINTS, 8), np.float32)
        simcc_y = np.zeros((1, NUM_KEYPOINTS, 8), np.float32)
        simcc_x[0, :, 6] = 0.9
        simcc_y[0, :, 2] = 0.7
        keypoints, scores = decode_simcc(simcc_x, simcc_y)
        self.assertTrue(np.allclose(keypoints[0], [3.0, 1.0]))
        self.assertTrue(np.allclose(scores[0], 0.7))


if __name__ == '__main__':
    unittest.main()
