"""The top-down pose model's output as the contract carries it: its SimCC bins as points in the crop, and those in the
delivered frame. Runs on a depthai 3 install."""

import unittest
from unittest.mock import Mock

import depthai as dai
import numpy as np

from modules.camera.oak4.models import keypoints_in_frame, simcc_keypoints
from modules.pose import NUM_KEYPOINTS


def crop_transformation() -> dai.ImgTransformation:
    """A 200x100 crop at (100, 50) of a 400x200 frame, scaled to 100x50."""
    crop = dai.ImgTransformation(400, 200)
    crop.addCrop(100, 50, 200, 100)
    crop.addScale(0.5, 0.5)
    crop.setSize(100, 50)
    return crop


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
        keypoints = keypoints_in_frame(points, np.full(NUM_KEYPOINTS, 0.75, np.float32), crop_transformation(), dai.ImgTransformation(400, 200))
        assert keypoints is not None
        self.assertEqual(keypoints.shape, (NUM_KEYPOINTS, 3))
        self.assertTrue(np.allclose(keypoints, [0.5, 0.375, 0.75], atol=1e-4))   # (200, 75) of 400x200

    def test_none_without_a_transformation(self) -> None:
        points, scores = np.zeros((NUM_KEYPOINTS, 2), np.float32), np.zeros(NUM_KEYPOINTS, np.float32)
        self.assertIsNone(keypoints_in_frame(points, scores, None, dai.ImgTransformation(400, 200)))
        self.assertIsNone(keypoints_in_frame(points, scores, crop_transformation(), None))


if __name__ == '__main__':
    unittest.main()
