"""The PC's pose crops at the camera's boxes: each frame's with its own image, whichever comes first, in order; with the
image None when it never comes; without a GPU and a camera."""

import unittest
from typing import cast

import numpy as np

from modules.camera import CameraCrop, CameraCrops, CameraFrame, FrameType
from modules.inference import CameraCropJoin, CameraCropJoinSettings, CropExtractor
from modules.inference.preprocessing.camera_crop_join import WAITING
from modules.pose import BBox, FrameDict
from modules.utils import Rect

BOX: Rect = Rect(0.2, 0.1, 0.3, 0.8)


class FakeCropStep:
    """Notes each call: its poses, its image and its capture times."""

    def __init__(self) -> None:
        self.heard: list[tuple[FrameDict, object, dict[int, float]]] = []

    def process(self, frames: FrameDict, snapshot: tuple) -> None:
        self.heard.append((frames, snapshot[0][0], snapshot[1]))


def crops(timestamp: float, *track_ids: int, straight: bool = True) -> CameraCrops:
    return CameraCrops(0, timestamp, True, [CameraCrop(track_id, track_id + 7, BOX) for track_id in track_ids], straightened=straight)


def snapshot(timestamp: float, image: object = 'image') -> tuple:
    return {0: image}, {0: timestamp}, None


class CameraCropJoinTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = CameraCropJoinSettings()
        self.crop_step = FakeCropStep()
        self.join = CameraCropJoin(self.settings, cast(CropExtractor, self.crop_step))
        self.join.start()

    def tearDown(self) -> None:
        self.join.stop()

    def heard(self) -> list[tuple[float, set[int], object]]:
        self.join.settle()
        return [(timestamps[0], set(poses), image) for poses, image, timestamps in self.crop_step.heard]

    def test_a_frame_s_crops_go_on_with_its_own_image_whichever_comes_first(self) -> None:
        self.join.submit_crops(crops(1.0, 0, 1))
        self.assertEqual(self.heard(), [])
        self.join.submit_snapshot(snapshot(1.0, 'a'))
        self.join.submit_snapshot(snapshot(2.0, 'b'))
        self.join.submit_crops(crops(2.0))
        self.assertEqual(self.heard(), [(1.0, {0, 1}, 'a'), (2.0, set(), 'b')])

    def test_crops_not_straight_before_their_camera_s_first_frame_go_on_empty_and_are_counted(self) -> None:
        self.join.submit_crops(crops(1.0, 0, straight=False))
        self.join.submit_snapshot(snapshot(1.0, 'a'))
        self.assertEqual(self.heard(), [(1.0, set(), 'a')])
        self.assertEqual(self.settings.dropped, 1)

    def test_a_pose_has_the_camera_s_box_straightened_as_its_frame(self) -> None:
        self.join.note_frame(CameraFrame(0, FrameType.VIDEO, np.zeros((4, 4, 3), np.uint8), 1.0, mirror=True, straightened=False))
        self.join.submit_crops(crops(1.0, 0, straight=False))
        self.join.submit_snapshot(snapshot(1.0))
        self.join.settle()
        pose = self.crop_step.heard[0][0][0]
        self.assertEqual((pose.track_id, pose.cam_id, pose.timestamp), (0, 0, 1.0))
        box = pose[BBox].to_rect()
        np.testing.assert_allclose((box.x, box.y, box.width, box.height), (0.5, 0.1, 0.3, 0.8), atol=1e-6)

    def test_a_later_image_says_a_frame_s_own_never_comes(self) -> None:
        self.join.submit_crops(crops(1.0, 0))
        self.join.submit_snapshot(snapshot(2.0))
        self.assertEqual(self.heard(), [(1.0, {0}, None)])
        self.assertEqual(self.settings.dropped, 0)          # it was dropped before

    def test_past_the_bound_the_oldest_go_on_without_their_image_and_are_counted(self) -> None:
        for n in range(WAITING + 1):
            self.join.submit_crops(crops(float(n), 0))
        self.assertEqual(self.heard(), [(0.0, {0}, None)])
        self.assertEqual(self.settings.dropped, 1)

    def test_an_image_before_the_first_crops_goes_nowhere(self) -> None:
        for n in range(WAITING + 3):
            self.join.submit_snapshot(snapshot(float(n)))
        self.join.submit_crops(crops(float(WAITING + 2), 0))
        self.assertEqual(self.heard(), [(float(WAITING + 2), {0}, 'image')])
        self.assertEqual(self.settings.dropped, 0)

    def test_a_frame_whose_crops_never_come_goes_on_in_its_place_with_its_players_missing(self) -> None:
        self.join.submit_crops(crops(1.0, 0, 2))
        for timestamp in (1.0, 2.0, 3.0):
            self.join.submit_snapshot(snapshot(timestamp))
        self.join.submit_crops(crops(3.0, 0))
        self.assertEqual(self.heard(), [(1.0, {0, 2}, 'image'), (2.0, {0, 2}, 'image'), (3.0, {0}, 'image')])
        missing = self.crop_step.heard[1][0]
        self.assertTrue(all(pose.timestamp == 2.0 and pose[BBox].valid_count == 0 for pose in missing.values()))
        self.assertEqual(self.settings.dropped, 0)          # the camera counts it

    def test_a_frame_the_camera_does_not_pose_goes_nowhere(self) -> None:
        self.join.submit_crops(crops(1.0, 0))
        self.join.submit_crops(CameraCrops(0, 2.0, False, [CameraCrop(0, 7, None)], straightened=True))
        for timestamp in (1.0, 2.0, 3.0):
            self.join.submit_snapshot(snapshot(timestamp))
        self.join.submit_crops(crops(3.0, 0))
        self.assertEqual(self.heard(), [(1.0, {0}, 'image'), (3.0, {0}, 'image')])

    def test_past_the_bound_the_oldest_image_goes_on_without_its_crops_which_then_come_too_late(self) -> None:
        self.join.submit_crops(crops(0.0, 0))
        for n in range(WAITING + 2):
            self.join.submit_snapshot(snapshot(float(n)))
        self.assertEqual([(t, players) for t, players, _ in self.heard()], [(0.0, {0}), (1.0, {0})])
        self.join.submit_crops(crops(1.0, 0))
        self.assertEqual(len(self.heard()), 2)
        self.assertEqual(self.settings.dropped, 1)


if __name__ == '__main__':
    unittest.main()
