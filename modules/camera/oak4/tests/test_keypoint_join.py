"""The two-model chain's join: a tracklet gets the keypoints and the slot of its player's crop, whichever of the two streams arrives
second; the frames go out in capture order, each once nothing it waits for may still come. Runs on a depthai 3
install."""

import unittest

import numpy as np

from modules.camera import CameraTracklet, TrackingStatus
from modules.camera.oak4.keypoint_join import KeypointJoin
from modules.camera.oak4.pose_gather import CropPose
from modules.utils import Rect

POINTS: np.ndarray = np.full((17, 3), 0.25, dtype=np.float32)
POSE: CropPose = CropPose(0, POINTS)


def tracklet(id: int) -> CameraTracklet:
    return CameraTracklet(cam_id=0, id=id, status=TrackingStatus.TRACKED, roi=Rect(0.0, 0.0, 0.1, 0.1),
                          age=1, timestamp=0.0)


class KeypointJoinTest(unittest.TestCase):
    def test_the_tracklet_takes_the_keypoints_of_its_player(self) -> None:
        join = KeypointJoin()
        points_far = np.full((17, 3), 0.75, dtype=np.float32)
        self.assertEqual(join.put_tracklets(7, 0.7, [tracklet(2), tracklet(1), tracklet(9)]), [])
        [(timestamp, joined)] = join.put_keypoints(7, 0.7, {1: POSE, 2: CropPose(1, points_far), 5: POSE})
        self.assertEqual((timestamp, [t.id for t in joined]), (0.7, [2, 1, 9]))
        np.testing.assert_array_equal(joined[0].keypoints, points_far)
        np.testing.assert_array_equal(joined[1].keypoints, POINTS)
        self.assertIsNone(joined[2].keypoints)          # a new player, with no crop yet
        self.assertEqual([t.track_id for t in joined], [1, 0, None])
        self.assertEqual(join.frames, {})

    def test_a_frame_whose_crops_are_not_cut_names_its_slots_and_counts_none(self) -> None:
        join = KeypointJoin()
        join.put_tracklets(1, 0.1, [tracklet(1)])
        [(_, joined)] = join.put_keypoints(1, 0.1, {1: CropPose(0, None)})
        self.assertEqual(([(t.track_id, t.keypoints) for t in joined], join.dropped), ([(0, None)], 0))

    def test_keypoints_first(self) -> None:
        join = KeypointJoin()
        self.assertEqual(join.put_keypoints(1, 0.1, {1: POSE}), [])
        [(timestamp, joined)] = join.put_tracklets(1, 0.1, [tracklet(1)])
        self.assertEqual(timestamp, 0.1)
        np.testing.assert_array_equal(joined[0].keypoints, POINTS)

    def test_a_frame_whose_keypoints_were_overtaken_goes_out_at_once_without_and_counts_one(self) -> None:
        counts: list[int] = []
        join = KeypointJoin(on_dropped=counts.append)
        join.put_tracklets(1, 0.1, [tracklet(1)])
        join.put_tracklets(2, 0.2, [tracklet(1)])
        out = join.put_keypoints(2, 0.2, {1: POSE})
        self.assertEqual([(t, [tr.keypoints is not None for tr in tracklets]) for t, tracklets in out],
                         [(0.1, [False]), (0.2, [True])])
        self.assertEqual((join.dropped, counts), (1, [1]))

    def test_a_frame_whose_tracklets_were_overtaken_goes_out_with_nothing_and_counts_none(self) -> None:
        join = KeypointJoin()
        join.put_keypoints(1, 0.1, {})
        join.put_keypoints(2, 0.2, {})
        self.assertEqual([t for t, _ in join.put_tracklets(2, 0.2, [])], [0.2])
        self.assertEqual((join.dropped, join.frames), (0, {}))

    def test_a_frame_goes_out_once_its_other_stream_is_silent_for_too_long(self) -> None:
        join = KeypointJoin(keep=2)
        out = [each for seq in range(1, 5) for each in join.put_tracklets(seq, seq / 10, [tracklet(1)])]
        self.assertEqual([t for t, _ in out], [0.1])    # frame 1 is older than 2 newer ones
        self.assertEqual((join.dropped, set(join.frames)), (1, {2, 3, 4}))

    def test_a_half_after_its_frame_went_out_is_turned_away(self) -> None:
        join = KeypointJoin()
        join.put_tracklets(1, 0.1, [])
        join.put_keypoints(4, 0.4, {})                  # frame 1 goes out without keypoints
        self.assertEqual(join.put_keypoints(1, 0.1, {}), [])
        self.assertEqual((join.dropped, set(join.frames)), (1, {4}))

    def test_a_half_before_clear_never_joins_the_frame_of_its_number_after_it(self) -> None:
        join = KeypointJoin()
        join.put_tracklets(3, 0.3, [])
        join.put_keypoints(9, 0.9, {})                  # frame 3 goes out
        join.put_tracklets(10, 1.0, [])
        join.clear()                                    # a new pipeline: frame 10's tracklets are left
        self.assertEqual(join.dropped, 2)
        self.assertEqual(join.put_tracklets(3, 1.8, []), [])           # a number gone out before the clear is not too late
        self.assertEqual(len(join.put_keypoints(3, 1.8, {})), 1)
        self.assertEqual(join.put_tracklets(9, 2.0, []), [])           # the new pipeline's frame 9 waits for its own keypoints
        self.assertEqual(set(join.frames), {9})


if __name__ == '__main__':
    unittest.main()
