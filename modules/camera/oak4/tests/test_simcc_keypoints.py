"""The top-down pose model's output as the contract carries it: its points in the crop, and those in the delivered frame.
Runs on a depthai 3 install."""

import struct
import unittest
from unittest.mock import Mock

import numpy as np

from modules.camera.oak4.crop import CROP_FORMAT, unpack_crops
from modules.camera.oak4.models import crop_keypoints, keypoints_in_frame
from modules.pose import NUM_KEYPOINTS


class CropKeypointsTest(unittest.TestCase):
    def test_the_points_and_their_scores(self) -> None:
        message = Mock()
        message.getTensor = lambda name, dequantize: np.full((1, NUM_KEYPOINTS, 3), [0.25, 0.5, 0.75], np.float32)
        points, scores = crop_keypoints(message)
        self.assertTrue(np.allclose(points, [0.25, 0.5]))
        self.assertTrue(np.allclose(scores, 0.75))


class KeypointsInFrameTest(unittest.TestCase):
    def test_the_crops_points_in_the_frame(self) -> None:
        points = np.full((NUM_KEYPOINTS, 2), [0.5, 0.25], np.float32)
        crop = unpack_crops(struct.pack(CROP_FORMAT, 7, 0.5, 0.5, 0.5, 0.5))[0]        # 200x100 at (100, 50) of 400x200
        keypoints = keypoints_in_frame(points, np.full(NUM_KEYPOINTS, 0.75, np.float32), crop)
        self.assertEqual((crop.track_id, keypoints.shape, keypoints.dtype), (7, (NUM_KEYPOINTS, 3), np.float32))
        self.assertTrue(np.allclose(keypoints, [0.5, 0.375, 0.75], atol=1e-6))         # (200, 75) of 400x200


if __name__ == '__main__':
    unittest.main()
