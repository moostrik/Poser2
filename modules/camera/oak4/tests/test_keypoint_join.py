"""The two-model chain's join: a tracklet gets the keypoints of the player whose box is its source detection,
whichever of the two streams arrives second; the frames go out in capture order, and an aged-out frame goes out with
what it has. Runs on a depthai 3 install."""

import unittest

import numpy as np

from modules.camera import CameraTracklet, TrackingStatus
from modules.camera.oak4.keypoint_join import KeypointJoin
from modules.utils import Rect


def tracklet(id: int) -> CameraTracklet:
    return CameraTracklet(cam_id=0, id=id, status=TrackingStatus.TRACKED, roi=Rect(0.0, 0.0, 0.1, 0.1),
                          age=1, timestamp=0.0)


class KeypointJoinTest(unittest.TestCase):
    def test_the_tracklet_takes_the_keypoints_of_its_detection(self) -> None:
        join = KeypointJoin()
        near = (0.1, 0.1, 0.3, 0.9)
        far = (0.6, 0.4, 0.7, 0.7)
        points_near = np.full((17, 3), 0.25, dtype=np.float32)
        points_far = np.full((17, 3), 0.75, dtype=np.float32)
        # The tracker lists the far player first; the detections and their keypoints have the near one first.
        self.assertEqual(join.put_tracklets(7, 0.7, [tracklet(2), tracklet(1), tracklet(9)], [far, near, (0.0, 0.0, 0.0, 0.0)]), [])
        [(timestamp, joined)] = join.put_keypoints(7, 0.7, [near, far], [points_near, points_far])
        self.assertEqual((timestamp, [t.id for t in joined]), (0.7, [2, 1, 9]))
        np.testing.assert_array_equal(joined[0].keypoints, points_far)
        np.testing.assert_array_equal(joined[1].keypoints, points_near)
        self.assertIsNone(joined[2].keypoints)          # a tracklet without a detection this frame
        self.assertEqual(join.frames, {})

    def test_frames_completed_out_of_order_go_out_in_order(self) -> None:
        join = KeypointJoin()
        join.put_tracklets(1, 0.1, [tracklet(1)], [(0.0, 0.0, 0.1, 0.1)])
        join.put_tracklets(2, 0.2, [tracklet(1)], [(0.0, 0.0, 0.1, 0.1)])
        self.assertEqual(join.put_keypoints(2, 0.2, [], []), [])          # frame 2 is complete, but 1 waits
        self.assertEqual([t for t, _ in join.put_keypoints(1, 0.1, [], [])], [0.1, 0.2])

    def test_a_tracklets_only_frame_aged_out_goes_out_without_keypoints_and_counts_one(self) -> None:
        counts: list[int] = []
        join = KeypointJoin(keep=2, on_dropped=counts.append)
        join.put_tracklets(1, 0.1, [tracklet(1)], [(0.0, 0.0, 0.1, 0.1)])
        join.put_tracklets(2, 0.2, [tracklet(1)], [(0.0, 0.0, 0.1, 0.1)])
        join.put_keypoints(2, 0.2, [], [])
        out = join.put_keypoints(4, 0.4, [], [])        # frame 1 is older than 2 newer ones
        self.assertEqual([(t, [tr.keypoints for tr in tracklets]) for t, tracklets in out], [(0.1, [None]), (0.2, [None])])
        self.assertEqual((join.dropped, counts), (1, [1]))

    def test_a_keypoints_only_frame_aged_out_goes_out_with_nothing_and_counts_none(self) -> None:
        join = KeypointJoin(keep=2)
        join.put_keypoints(1, 0.1, [], [])
        self.assertEqual(join.put_keypoints(4, 0.4, [], []), [])
        self.assertEqual(join.dropped, 0)
        self.assertEqual(set(join.frames), {4})

    def test_a_half_after_its_frame_went_out_is_turned_away(self) -> None:
        join = KeypointJoin(keep=2)
        join.put_tracklets(1, 0.1, [], [])
        join.put_keypoints(4, 0.4, [], [])              # frame 1 goes out without keypoints
        self.assertEqual(join.put_keypoints(1, 0.1, [], []), [])
        self.assertEqual((join.dropped, set(join.frames)), (1, {4}))

    def test_a_half_before_clear_never_joins_the_frame_of_its_number_after_it(self) -> None:
        join = KeypointJoin(keep=2)
        join.put_tracklets(3, 0.3, [], [])
        join.put_keypoints(9, 0.9, [], [])              # frame 3 goes out
        join.put_tracklets(10, 1.0, [], [])
        join.clear()                                    # a new pipeline: frame 9's keypoints and 10's tracklets are left
        self.assertEqual(join.dropped, 2)               # 3 aged out, 10 held its tracklets
        self.assertEqual(join.put_tracklets(3, 1.8, [], []), [])       # a number gone out before the clear is not too late
        self.assertEqual(len(join.put_keypoints(3, 1.8, [], [])), 1)
        self.assertEqual(join.put_tracklets(9, 2.0, [], []), [])       # the new pipeline's frame 9 waits for its own keypoints
        self.assertEqual(set(join.frames), {9})


if __name__ == '__main__':
    unittest.main()
