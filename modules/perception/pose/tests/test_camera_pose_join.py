"""The camera's poses: each pose of the crop step with the points its camera found of its slot in its own capture, in the
box it was cut at; sets in order, each whole; without a GPU and a camera."""

import unittest

import numpy as np

from modules.camera import CameraFrame, CameraPose, CameraPoses, FrameType
from modules.perception import CameraPoseJoin
from modules.perception.pose.camera_pose_join import WAITING
from modules.perception.preprocessing.crop import Image
from modules.pose import BBox, Frame, FrameDict, Points2D, has_points
from modules.utils import Rect

SIZE: tuple[int, int] = (1000, 800)                 # a 5:4 image
BOX: Rect = Rect(0.2, 0.1, 0.6, 1.0)                # the padded window the crop step cut, past the image's bottom


def keypoints(x: float = 0.5, y: float = 0.6, score: float = 0.9) -> np.ndarray:
    return np.full((17, 3), (x, y, score), dtype=np.float32)


def message(timestamp: float, *poses: CameraPose, cam_id: int = 0, straight: bool = True) -> CameraPoses:
    return CameraPoses(cam_id, timestamp, list(poses), straightened=straight)


def cut(timestamp: float, *track_ids: int, cam_id: int = 0, cropped: bool = True) -> tuple[FrameDict, dict[int, Image], dict[int, float]]:
    """The crop step's poses of an image, each with its crop, or None where its image was dropped, and
    the image's capture time."""
    crop: object = object() if cropped else None
    poses = {t: Frame(t, cam_id, timestamp, {BBox: BBox.from_rect(BOX)}) for t in track_ids}
    return poses, {t: Image(crop=crop) for t in track_ids}, {cam_id: timestamp}      # pyright: ignore[reportArgumentType]


class CameraPoseJoinTest(unittest.TestCase):
    def setUp(self) -> None:
        self.join = CameraPoseJoin()
        self.out: list[FrameDict] = []
        self.timestamps: list[dict[int, float]] = []

        def on_set(poses: FrameDict, timestamps: dict[int, float]) -> None:
            self.out.append(poses)
            self.timestamps.append(timestamps)
        self.join.add_pose_set_callback(on_set)
        self.join.start()

    def tearDown(self) -> None:
        self.join.stop()

    def stamps(self) -> list[list[float]]:
        self.join.settle()
        return [[pose.timestamp for pose in frames.values()] for frames in self.out]

    def points(self) -> list[bool]:
        """Of each set's poses, all whether they have points."""
        self.join.settle()
        return [has_points(pose) for frames in self.out for pose in frames.values()]

    def test_a_keypoint_lands_where_it_is_in_the_crop(self) -> None:
        points = keypoints()
        points[0, :2] = (500 / SIZE[0], 480 / SIZE[1])          # pixel (500, 480): the crop holds columns 200 to 800, rows 80 to 880
        points[1, :2] = (np.nan, np.nan)
        self.join.submit_cam_poses(message(1.0, CameraPose(0, points, BOX)))
        self.join.submit(*cut(1.0, 0))
        self.join.settle()
        pose = self.out[0][0]
        found = pose[Points2D]
        np.testing.assert_allclose(found.values[0], ((500 - 200) / 600, (480 - 80) / 800), atol=1e-5)
        self.assertAlmostEqual(float(found.scores[0]), 0.9, places=5)
        self.assertTrue(np.isnan(found.values[1]).all() and found.scores[1] == 0.0)
        box = pose[BBox].to_rect()
        np.testing.assert_allclose([box.x, box.y, box.width, box.height], [BOX.x, BOX.y, BOX.width, BOX.height], atol=1e-5)

    def test_its_points_are_straightened_as_their_frame(self) -> None:
        self.join.note_frame(CameraFrame(0, FrameType.VIDEO, np.zeros((4, 4, 3), np.uint8), 1.0, mirror=True, straightened=False))
        for straight, x in ((False, 0.3), (True, 0.7)):             # a marked message passes as it is
            self.join.submit_cam_poses(message(1.0 + straight, CameraPose(0, keypoints(0.7), BOX), straight=straight))
            self.join.submit(*cut(1.0 + straight, 0))
            self.join.settle()
            self.assertAlmostEqual(float(self.out[-1][0][Points2D].values[0, 0]), (x - 0.2) / 0.6, places=5)

    def test_poses_not_straight_before_their_camera_s_first_frame_give_no_points_and_are_counted(self) -> None:
        self.join.submit_cam_poses(message(1.0, CameraPose(0, keypoints(), BOX), straight=False))
        self.join.submit(*cut(1.0, 0))
        self.assertEqual(self.points(), [False])
        self.assertEqual(self.join._drop_warning.total, 1)

    def test_a_pose_waits_for_its_own_capture_s_points(self) -> None:
        self.join.submit_cam_poses(message(0.9, CameraPose(0, keypoints(0.2), BOX)))
        self.join.submit(*cut(1.0, 0))
        self.assertEqual(self.stamps(), [])
        self.join.submit_cam_poses(message(1.0, CameraPose(0, keypoints(0.5), BOX)))
        self.assertEqual(self.points(), [True])
        self.assertAlmostEqual(float(self.out[0][0][Points2D].values[0, 0]), 0.5, places=5)

    def test_a_later_message_says_a_pose_s_own_was_lost_and_it_goes_on_with_nan_points(self) -> None:
        self.join.submit(*cut(1.0, 0))
        self.join.submit_cam_poses(message(1.02, CameraPose(0, keypoints(), BOX)))
        self.assertEqual(self.points(), [False])
        self.assertTrue(np.isnan(self.out[0][0][Points2D].values).all())
        self.assertEqual(self.join._drop_warning.total, 0)                  # the camera counts it

    def test_a_pose_takes_its_slot_s_also_without_its_image(self) -> None:
        self.join.submit(*cut(1.0, 1, cropped=False))
        self.join.submit_cam_poses(message(1.0, CameraPose(0, keypoints(0.2), BOX), CameraPose(1, keypoints(0.5), BOX)))
        self.assertEqual(self.points(), [True])
        self.assertAlmostEqual(float(self.out[0][1][Points2D].values[0, 0]), 0.5, places=5)

    def test_a_pose_without_a_box_takes_no_points(self) -> None:
        self.join.submit({0: Frame(0, 0, 1.0)}, {0: Image(crop=None)}, {0: 1.0})
        self.join.submit_cam_poses(message(1.0, CameraPose(0, keypoints(), BOX)))
        self.assertEqual(self.points(), [False])
        self.assertEqual(float(self.out[0][0][Points2D].scores.max()), 0.0)

    def test_a_player_without_points_goes_on_with_nan_points_in_order(self) -> None:
        for timestamp in (1.0, 2.0):
            self.join.submit(*cut(timestamp, 0))
        self.join.submit({}, {}, {0: 2.5})
        self.join.submit(*cut(3.0, 0))
        self.join.submit_cam_poses(message(1.0))                                        # not cut, or nobody
        self.join.submit_cam_poses(message(2.0, CameraPose(1, keypoints(), BOX)))            # another slot's
        self.join.submit_cam_poses(message(3.0, CameraPose(0, keypoints(), BOX)))
        self.assertEqual(self.stamps(), [[1.0], [2.0], [], [3.0]])
        self.assertEqual(self.points(), [False, False, True])

    def test_an_empty_set_goes_on_in_its_place(self) -> None:
        self.join.submit(*cut(1.0, 0))
        self.join.submit({}, {}, {0: 1.02})
        self.assertEqual(self.stamps(), [])
        self.join.submit_cam_poses(message(1.0, CameraPose(0, keypoints(), BOX)))
        self.assertEqual(self.stamps(), [[1.0], []])
        self.assertEqual(self.timestamps, [{0: 1.0}, {0: 1.02}])    # it names its image

    def test_a_set_of_two_cameras_goes_on_whole(self) -> None:
        poses, crops, captured = cut(1.0, 0)
        others, other_crops, other_captured = cut(1.01, 1, cam_id=1)
        self.join.submit(poses | others, crops | other_crops, captured | other_captured)
        self.join.submit_cam_poses(message(1.0, CameraPose(0, keypoints(), BOX)))
        self.assertEqual(self.stamps(), [])
        self.join.submit_cam_poses(message(1.01, CameraPose(1, keypoints(), BOX), cam_id=1))
        self.assertEqual(self.stamps(), [[1.0, 1.01]])
        self.assertEqual(self.points(), [True, True])

    def test_past_the_bound_the_oldest_goes_on_without_points_and_is_counted(self) -> None:
        for n in range(WAITING + 2):
            self.join.submit(*cut(float(n), 0))
        self.assertEqual(self.stamps(), [[0.0], [1.0]])
        self.assertEqual(self.points(), [False, False])
        self.assertEqual(self.join._drop_warning.total, 2)


if __name__ == '__main__':
    unittest.main()
