"""The recorder's pose packing: an image set's poses go in as they are and are packed into `FramePoses` on the join's
thread, one per camera of its capture times, the poses without points with NaN points, nobody as an empty entry."""

import unittest

import numpy as np

from modules.pose import BBox, Frame, FrameDict, Points2D
from modules.utils import Rect

from ..recording_join import RecordingJoin, frame_poses
from .recordings import BOX, POINTS, cam_frame, poses


def without_points(track_id: int, timestamp: float) -> Frame:
    return Frame(track_id=track_id, cam_id=0, timestamp=timestamp, features={BBox: BBox.from_rect(Rect(0.5, 0.5, 0.2, 0.2))})


class FramePosesTest(unittest.TestCase):
    def test_the_poses_per_camera_one_without_points_with_nan_points(self) -> None:
        frames: FrameDict = poses(2.0) | {1: without_points(1, 2.0)}
        [kept] = frame_poses(frames, {0: 2.0}, 2.05)
        self.assertEqual((kept.cam_id, kept.timestamp, kept.arrival, list(kept.poses)), (0, 2.0, 2.05, [3, 1]))
        box, points = kept.poses[3]
        np.testing.assert_array_almost_equal(box, [BOX.x, BOX.y, BOX.width, BOX.height])
        np.testing.assert_array_almost_equal(points, POINTS)
        _, missing = kept.poses[1]
        self.assertTrue(np.isnan(missing[:, :2]).all() and (missing[:, 2] == 0.0).all())

    def test_a_camera_of_the_set_with_nobody_in_it_has_an_empty_entry_at_its_own_capture(self) -> None:
        kept = {frame.cam_id: frame for frame in frame_poses(poses(2.0), {0: 2.0, 1: 2.003}, 2.05)}
        self.assertEqual((kept[0].timestamp, list(kept[0].poses)), (2.0, [3]))
        self.assertEqual((kept[1].timestamp, kept[1].poses, kept[1].arrival), (2.003, {}, 2.05))


class PosePackingTest(unittest.TestCase):
    def test_the_packed_poses_reach_the_capture(self) -> None:
        join = RecordingJoin(with_depth=False)
        join.expect_tracks(0, tracklets=False, poses=True)
        captures = []
        join.add_capture_callback(captures.append)
        join.start()
        try:
            join.submit_frame(cam_frame(0, 0, 1.0))
            join.submit_poses(poses(1.0), {0: 1.0}, 1.05)
            join.settle()
            self.assertEqual(len(captures), 1)
            self.assertIsNotNone(captures[0].poses)
            self.assertEqual(captures[0].poses.arrival, 1.05)
        finally:
            join.stop()


if __name__ == '__main__':
    unittest.main()
