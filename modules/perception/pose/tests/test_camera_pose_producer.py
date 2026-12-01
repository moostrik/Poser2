"""The camera's poses as pose sets: each pose in its crop's box, in the order of the messages; without a camera."""

import unittest
from unittest.mock import patch

import numpy as np

from modules.camera import CameraPose, CameraPoses
from modules.perception import CameraPoseProducer
from modules.pose import BBox, FrameDict, Points2D, has_points
from modules.utils import Rect

SIZE: tuple[int, int] = (1000, 800)                 # a 5:4 image
BOX: Rect = Rect(0.2, 0.1, 0.6, 1.0)                # a crop past the image's bottom


def keypoints(x: float = 0.5, y: float = 0.6, score: float = 0.9) -> np.ndarray:
    return np.full((17, 3), (x, y, score), dtype=np.float32)


def message(timestamp: float, *poses: CameraPose) -> CameraPoses:
    return CameraPoses(0, timestamp, list(poses), straightened=True)


class CameraPoseProducerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.producer = CameraPoseProducer(2)
        self.out: list[tuple[FrameDict, dict[int, float]]] = []
        self.frames: list[FrameDict] = []
        self.producer.add_pose_set_callback(lambda poses, timestamps: self.out.append((poses, timestamps)))
        self.producer.add_frames_callback(self.frames.append)
        self.producer.start()

    def tearDown(self) -> None:
        self.producer.stop()

    def hand(self, *messages: CameraPoses) -> None:
        for each in messages:
            self.producer.submit(each)
        self.producer.settle()

    def test_it_can_emit_a_slot_per_player(self) -> None:
        self.assertEqual(self.producer.track_ids, [0, 1])

    def test_a_keypoint_lands_where_it_is_in_the_crop(self) -> None:
        points = keypoints()
        points[0, :2] = (500 / SIZE[0], 480 / SIZE[1])          # pixel (500, 480): the crop holds columns 200 to 800, rows 80 to 880
        points[1, :2] = (np.nan, np.nan)
        self.hand(message(1.0, CameraPose(0, points, BOX)))
        pose = self.out[0][0][0]
        found = pose[Points2D]
        self.assertEqual((pose.track_id, pose.cam_id, pose.timestamp), (0, 0, 1.0))
        np.testing.assert_allclose(found.values[0], ((500 - 200) / 600, (480 - 80) / 800), atol=1e-5)
        self.assertAlmostEqual(float(found.scores[0]), 0.9, places=5)
        self.assertTrue(np.isnan(found.values[1]).all() and found.scores[1] == 0.0)
        box = pose[BBox].to_rect()
        np.testing.assert_allclose([box.x, box.y, box.width, box.height], [BOX.x, BOX.y, BOX.width, BOX.height], atol=1e-5)

    def test_a_pose_without_a_box_goes_on_without_points(self) -> None:
        self.hand(message(1.0, CameraPose(1, np.full((17, 3), np.nan, np.float32), None)))
        pose = self.out[0][0][1]
        self.assertFalse(has_points(pose))
        self.assertEqual(pose[BBox].valid_count, 0)

    def test_each_message_is_a_set_in_order_an_empty_one_too(self) -> None:
        self.hand(message(1.0, CameraPose(0, keypoints(), BOX)), message(2.0), message(3.0, CameraPose(1, keypoints(), BOX)))
        self.assertEqual([(set(poses), timestamps) for poses, timestamps in self.out], [({0}, {0: 1.0}), (set(), {0: 2.0}), ({1}, {0: 3.0})])
        self.assertEqual([set(poses) for poses in self.frames], [{0}, set(), {1}])

    def test_a_message_that_fails_goes_on_with_its_players_without_points(self) -> None:
        with patch('modules.perception.pose.camera_pose_producer.points_in_box', side_effect=ValueError), self.assertLogs(level='ERROR'):
            self.hand(message(1.0, CameraPose(0, keypoints(), BOX)))
        self.assertEqual([has_points(pose) for pose in self.out[0][0].values()], [False])


if __name__ == '__main__':
    unittest.main()
