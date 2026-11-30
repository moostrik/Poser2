"""The gather of a frame's poses: a crop's points in the frame, the Script's source holding the function tested, and its
message unpacked as the contract carries it. Runs without a device, on a depthai 3 install (`.venv`)."""

import struct
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from modules.camera.oak4.pose_crop import CROP_FORMAT, CROPS, CROPS_FORMAT, POSE_FORMAT
from modules.camera.oak4.pose_gather import GATHER_SCRIPT, keypoints_in_frame, POSES, unpack_poses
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


class GatherScriptTest(unittest.TestCase):
    """The Script run here, its messages faked: each frame's message, and the pose outputs it takes."""

    def test_a_cut_frame_takes_an_output_a_crop_and_another_none(self) -> None:
        def crops(cut: bool, *players: tuple) -> MagicMock:
            packed = struct.pack(CROPS_FORMAT, 0, cut) + b''.join(struct.pack(CROP_FORMAT, *player) for player in players)
            return MagicMock(**{'getData.return_value': packed})
        whole = (0.5, 0.5, 1.0, 1.0)
        waiting = {CROPS: [crops(True, (0, 7, *whole), (1, 8, 0.5, 0.5, 0.5, 0.5)), crops(False, (0, 7, *whole)), crops(True)],
                   POSES: [MagicMock(**{'getTensor.return_value': np.array(POINTS)}) for _ in range(3)]}
        sent: list[dict] = []
        outputs = MagicMock()
        outputs.__getitem__.return_value.send = lambda message: sent.append(unpack_poses(message.setData.call_args[0][0]))
        inputs = {name: SimpleNamespace(get=lambda messages=messages: messages.pop(0)) for name, messages in waiting.items()}
        errors: list[str] = []
        exec(GATHER_SCRIPT, {'node': SimpleNamespace(inputs=inputs, outputs=outputs, error=errors.append), 'Buffer': MagicMock})
        self.assertEqual(errors, ['pop from empty list'])       # the frames ran out, and nothing else went wrong
        self.assertEqual([{device_id: pose.keypoints is not None for device_id, pose in poses.items()} for poses in sent],
                         [{7: True, 8: True}, {7: False}, {}])
        np.testing.assert_allclose(sent[0][8].keypoints[0], (0.5, 0.375, 0.75))
        self.assertEqual(len(waiting[POSES]), 1)


class UnpackPosesTest(unittest.TestCase):
    def test_each_player_s_points(self) -> None:
        poses = unpack_poses(struct.pack(POSE_FORMAT, 1, 7, True, *IN_FRAME) + struct.pack(POSE_FORMAT, 0, 2, True, *POINTS))
        assert poses[7].keypoints is not None and poses[2].keypoints is not None
        self.assertEqual({device_id: pose.track_id for device_id, pose in poses.items()}, {7: 1, 2: 0})
        self.assertEqual((poses[7].keypoints.shape, poses[7].keypoints.dtype), ((NUM_KEYPOINTS, 3), np.float32))
        np.testing.assert_allclose(poses[7].keypoints, [[0.5, 0.375, 0.75]] * NUM_KEYPOINTS)
        np.testing.assert_allclose(poses[2].keypoints, [[0.5, 0.25, 0.75]] * NUM_KEYPOINTS)

    def test_a_frame_whose_crops_are_not_cut_names_its_players(self) -> None:
        poses = unpack_poses(struct.pack(POSE_FORMAT, 1, 7, False, *POINTS))
        self.assertEqual((poses[7].track_id, poses[7].keypoints), (1, None))

    def test_a_frame_without_players(self) -> None:
        self.assertEqual(unpack_poses(b''), {})


if __name__ == '__main__':
    unittest.main()
