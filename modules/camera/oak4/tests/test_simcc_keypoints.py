"""The top-down pose model's output as the contract carries it: its SimCC bins as points in the crop, and those in the
delivered frame. Runs on a depthai 3 install."""

import struct
import unittest
from unittest.mock import Mock

import numpy as np

from modules.camera.oak4.crop import CROP_FORMAT, unpack_crops
from modules.camera.oak4.models import keypoints_in_frame, simcc_keypoints
from modules.pose import NUM_KEYPOINTS


class SimccKeypointsTest(unittest.TestCase):
    def test_the_bins_normalized_to_the_crop(self) -> None:
        simcc = {'simcc_x': np.zeros((1, NUM_KEYPOINTS, 576), np.float16), 'simcc_y': np.zeros((1, NUM_KEYPOINTS, 768), np.float16)}
        simcc['simcc_x'][:, :, 144] = 0.75
        simcc['simcc_y'][:, :, 384] = 0.5
        message = Mock()
        message.getTensor = lambda name, dequantize: simcc[name]
        points, scores = simcc_keypoints(message)
        self.assertTrue(np.allclose(points, [0.25, 0.5]))       # 72 of 288, 192 of 384
        self.assertTrue(np.allclose(scores, 0.5))


class KeypointsInFrameTest(unittest.TestCase):
    def test_the_crops_points_in_the_frame(self) -> None:
        points = np.full((NUM_KEYPOINTS, 2), [0.5, 0.25], np.float32)
        crop = unpack_crops(struct.pack(CROP_FORMAT, 7, 0.5, 0.5, 0.5, 0.5))[0]        # 200x100 at (100, 50) of 400x200
        keypoints = keypoints_in_frame(points, np.full(NUM_KEYPOINTS, 0.75, np.float32), crop)
        self.assertEqual((crop.track_id, keypoints.shape, keypoints.dtype), (7, (NUM_KEYPOINTS, 3), np.float32))
        self.assertTrue(np.allclose(keypoints, [0.5, 0.375, 0.75], atol=1e-6))         # (200, 75) of 400x200


if __name__ == '__main__':
    unittest.main()
