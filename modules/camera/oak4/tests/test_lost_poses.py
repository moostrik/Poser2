"""The frames whose poses were lost: which they are, and that the gather's receiver hands each on in its place with
the last players missing. Runs without a device, on a depthai 3 install (`.venv`)."""

import struct
import unittest
from datetime import timedelta
from unittest.mock import MagicMock

import numpy as np

from modules.camera import CameraPose
from modules.camera.oak4.stages.lost_poses import NOTED, LostPoses
from modules.camera.oak4.stages.pose_crop import POSE_FORMAT
from modules.camera.oak4.stages.pose_gather import PoseGatherReceiver
from modules.camera.oak4.stages.models import NUM_KEYPOINTS
from modules.utils import DropWarning, Rect


def poses(*track_ids: int) -> list[CameraPose]:
    return [CameraPose(track_id, np.full((NUM_KEYPOINTS, 3), 0.5, np.float32), Rect(0.0, 0.0, 1.0, 1.0)) for track_id in track_ids]


class LostPosesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lost = LostPoses()

    def before(self, timestamp: float, *track_ids: int) -> list[tuple[float, list[int]]]:
        return [(time, [pose.track_id for pose in missing]) for time, missing in self.lost.before(timestamp, poses(*track_ids))]

    def note(self, *timestamps: float) -> None:
        for timestamp in timestamps:
            self.lost.note(timestamp)

    def test_a_frame_whose_poses_come_is_not_lost(self) -> None:
        self.note(1.0, 2.0)
        self.assertEqual((self.before(1.0, 0), self.before(2.0, 0)), ([], []))

    def test_a_lost_one_is_said_with_the_last_players_and_two_in_a_row_in_order(self) -> None:
        self.note(1.0, 2.0)
        self.before(1.0, 0, 2)
        self.note(3.0, 4.0, 5.0)
        self.assertEqual(self.before(4.0, 1), [(2.0, [0, 2]), (3.0, [0, 2])])
        self.assertEqual(self.before(5.0, 1), [])

    def test_a_missing_pose_has_no_box_and_no_points(self) -> None:
        self.note(1.0, 2.0)
        self.lost.before(1.0, poses(0))
        self.note(3.0)
        [(_, [missing])] = self.lost.before(3.0, poses(0))
        self.assertIsNone(missing.box)
        self.assertTrue(np.isnan(missing.keypoints[:, :2]).all())
        self.assertEqual((missing.keypoints.shape, float(missing.keypoints[:, 2].max())), ((NUM_KEYPOINTS, 3), 0.0))

    def test_after_an_empty_message_a_lost_frame_has_nobody(self) -> None:
        self.note(1.0, 2.0, 3.0)
        self.before(1.0)
        self.assertEqual(self.before(3.0, 0), [(2.0, [])])

    def test_none_before_the_first_message(self) -> None:
        self.note(1.0, 2.0)
        self.assertEqual(self.before(2.0, 0), [])

    def test_a_frame_noted_after_its_poses_or_a_later_frame_s_is_not_lost(self) -> None:
        self.before(1.0, 0)
        self.note(1.0)
        self.assertEqual(self.before(2.0, 0), [])

    def test_when_the_poses_stop_nothing_is_said_and_the_oldest_frames_are_forgotten(self) -> None:
        self.note(0.0)
        self.before(0.0, 0)
        self.note(*(float(n) for n in range(1, NOTED + 11)))
        lost = self.before(float(NOTED + 11), 0)
        self.assertEqual((len(lost), lost[0][0]), (NOTED, 11.0))

    def test_cleared_it_knows_no_frame_and_no_player(self) -> None:
        self.note(1.0)
        self.before(1.0, 0)
        self.note(2.0)
        self.lost.clear()
        self.note(3.0)
        self.assertEqual(self.before(4.0, 0), [])


class LostPosesOfTheGatherTest(unittest.TestCase):
    def test_a_lost_frame_goes_out_ahead_of_the_next_poses_at_its_capture(self) -> None:
        out: list[tuple[list[CameraPose], float]] = []
        offset: float = 100.0
        receiver = PoseGatherReceiver(0, DropWarning('Camera 0', 'poses'), lambda found, timestamp: out.append((found, timestamp)), offset)
        data: bytes = struct.pack(POSE_FORMAT, 1, 7, 0.5, 0.5, 1.0, 1.0, *[0.5] * NUM_KEYPOINTS * 3)
        for number in range(3):
            receiver.video(offset + number + 1.0)
            if number != 1:
                receiver.poses('', MagicMock(**{'getData.return_value': data, 'getSequenceNum.return_value': number,
                                                'getTimestamp.return_value': timedelta(seconds=number + 1.0)}))
        self.assertEqual([round(timestamp - offset) for _, timestamp in out], [1, 2, 3])
        self.assertEqual([[pose.track_id for pose in found] for found, _ in out], [[1]] * 3)
        self.assertEqual([found[0].box is None for found, _ in out], [False, True, False])


if __name__ == '__main__':
    unittest.main()
