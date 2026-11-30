"""The gather of a frame's poses: a crop's points in the frame, the Script's source holding the function tested, and its
message unpacked as the contract carries it. Runs without a device, on a depthai 3 install (`.venv`)."""

import struct
import unittest

import numpy as np

from modules.camera.oak4.pose_gather import GATHER_SCRIPT, keypoints_in_frame, POSE_FORMAT, unpack_poses
from modules.pose import NUM_KEYPOINTS

POINTS: list[float] = [0.5, 0.25, 0.75] * NUM_KEYPOINTS
IN_FRAME: list[float] = [0.5, 0.375, 0.75] * NUM_KEYPOINTS      # (200, 75) of 400x200, the crop 200x100 at (100, 50)


class KeypointsInFrameTest(unittest.TestCase):
    def test_the_crop_s_points_in_the_frame(self) -> None:
        self.assertEqual(keypoints_in_frame(POINTS, 0.5, 0.5, 0.5, 0.5), IN_FRAME)

    def test_the_corners_of_a_crop_past_the_frame(self) -> None:
        corners = keypoints_in_frame([0.0, 0.0, 1.0, 1.0, 1.0, 1.0], 0.1, 0.9, 0.4, 0.6)
        np.testing.assert_allclose(corners, [-0.1, 0.6, 1.0, 0.3, 1.2, 1.0], atol=1e-12)

    def test_the_script_runs_the_function_tested(self) -> None:
        compile(GATHER_SCRIPT, 'script', 'exec')
        scope: dict = {}
        exec(GATHER_SCRIPT[:GATHER_SCRIPT.index('try:')], scope)        # what the device defines before its loop
        self.assertEqual(scope['keypoints_in_frame'](POINTS, 0.5, 0.5, 0.5, 0.5), IN_FRAME)


class UnpackPosesTest(unittest.TestCase):
    def test_each_player_s_points(self) -> None:
        poses = unpack_poses(struct.pack(POSE_FORMAT, 1, 7, *IN_FRAME) + struct.pack(POSE_FORMAT, 0, 2, *POINTS))
        self.assertEqual({device_id: pose.track_id for device_id, pose in poses.items()}, {7: 1, 2: 0})
        self.assertEqual((poses[7].keypoints.shape, poses[7].keypoints.dtype), ((NUM_KEYPOINTS, 3), np.float32))
        np.testing.assert_allclose(poses[7].keypoints, [[0.5, 0.375, 0.75]] * NUM_KEYPOINTS)
        np.testing.assert_allclose(poses[2].keypoints, [[0.5, 0.25, 0.75]] * NUM_KEYPOINTS)

    def test_a_frame_without_players(self) -> None:
        self.assertEqual(unpack_poses(b''), {})


if __name__ == '__main__':
    unittest.main()
