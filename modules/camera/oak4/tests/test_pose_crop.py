"""The camera's crop of a player: its rectangle against the PC's on the same boxes, the Script's source holding the
function tested, and the players the Script picks. Runs without a device, on a depthai 3 install (`.venv`)."""

import struct
import unittest
from collections import defaultdict
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import depthai as dai
import numpy as np

from modules.camera import CameraCrop
from modules.camera.oak4.pose_crop import CROP_FORMAT, CROP_FRAMES, CROPS, CROPS_FORMAT, FRAMES, LAST_POSES, POSE_FORMAT, \
    SETTINGS, TRACKLETS, crop_rectangle, crop_script, pack_settings, unpack_crops
from modules.pose import NUM_KEYPOINTS
from modules.settings import BaseSettings, Field
from modules.tracker import PerCamTrackerSettings
from modules.utils import Rect

FRAME: tuple[int, int] = (992, 800)
CROP: tuple[int, int] = (192, 256)
PADDING: float = 0.25
BOXES: list[Rect] = [Rect(0.35, 0.15, 0.2, 0.8),        # standing: the height counts
                     Rect(0.1, 0.5, 0.7, 0.2),          # arms out: the width counts
                     Rect(0.77, 0.14, 0.23, 0.86),      # at the frame's edge, its crop past it
                     Rect(0.0, 0.0, 1.0, 1.0),
                     Rect(0.5, 0.5, 0.01, 0.015)]


def rectangle(box: Rect) -> tuple[float, float, float, float]:
    return crop_rectangle(box.x, box.y, box.x + box.width, box.y + box.height, *FRAME, *CROP, PADDING)


class CropRectangleTest(unittest.TestCase):
    def test_it_is_the_pc_s(self) -> None:
        for box in BOXES:
            with self.subTest(box=box):
                padded = box.zoom(1.0 + PADDING).denormalized(Rect(0.0, 0.0, *map(float, FRAME)))
                on_pc = Rect(0, 0, *CROP).aspect_fill(padded)       # as `CropExtractor` cuts it
                x, y, width, height = rectangle(box)
                np.testing.assert_allclose((x - width / 2.0, y - height / 2.0, width, height),
                                           (on_pc.x, on_pc.y, on_pc.width, on_pc.height), atol=1e-6)

    def test_it_has_the_model_s_aspect_and_the_pc_s_padding(self) -> None:
        for box in BOXES:
            _, _, width, height = rectangle(box)
            self.assertAlmostEqual(width / height, CROP[0] / CROP[1])
        self.assertAlmostEqual(rectangle(BOXES[0])[3], 0.8 * FRAME[1] * 1.25)

    def test_the_script_runs_the_function_tested(self) -> None:
        source: str = crop_script(*CROP, dai.ImgFrame.Type.BGR888i, 0, 1)
        compile(source, 'script', 'exec')
        scope: dict = {}
        exec(source[:source.index('try:')], scope)          # what the device defines before its loop
        for box in BOXES:
            self.assertEqual(scope['crop_rectangle'](box.x, box.y, box.x + box.width, box.y + box.height, *FRAME, *CROP,
                                                     PADDING), rectangle(box))


NEW, TRACKED, LOST, REMOVED = (dai.Tracklet.TrackingStatus.NEW, dai.Tracklet.TrackingStatus.TRACKED,
                               dai.Tracklet.TrackingStatus.LOST, dai.Tracklet.TrackingStatus.REMOVED)


class FakeInput:
    """A Script's input with messages waiting; a `get` without one ends the Script's loop."""

    def __init__(self) -> None:
        self.waiting: list = []

    def get(self):
        return self.waiting.pop(0)

    def tryGet(self):
        return self.waiting.pop(0) if self.waiting else None


def tracklet(device_id: int, status=TRACKED, *, x: float = 0.4, age: int = 10):
    box = SimpleNamespace(xmin=x, ymin=0.2, xmax=x + 0.2, ymax=0.9)
    return SimpleNamespace(id=device_id, status=status, age=age, roi=Rect(x, 0.2, 0.2, 0.7), srcImgDetection=box)


def tracklets(seconds: float, *found):
    return SimpleNamespace(tracklets=list(found), getTimestamp=lambda: timedelta(seconds=seconds))


class PoseCropSettings(BaseSettings):
    """The PC's pose crop's settings, as an app's hold them."""
    padding:  Field[float] = Field(PADDING)
    interval: Field[int]   = Field(1)


def tracker_settings(delay: float = 0.0) -> PerCamTrackerSettings:
    """The tracker's settings with which a track enters `delay` seconds after its first frame, by default in it."""
    settings = PerCamTrackerSettings()
    settings.enter.delay = delay
    return settings


def gates(tracker: PerCamTrackerSettings, crop: PoseCropSettings = PoseCropSettings()):
    data: bytes = pack_settings(tracker, crop)
    return SimpleNamespace(input=SETTINGS, getData=lambda: data)


def gathered(slot: int, device_id: int, points: list[float] | None):
    """The gather Script's message of one player, its points flat; None, in a frame not cut."""
    data: bytes = struct.pack(POSE_FORMAT, slot, device_id, points is not None, *(points or [0.0] * NUM_KEYPOINTS * 3))
    return SimpleNamespace(input=LAST_POSES, getData=lambda: data)


class UnpackCropsTest(unittest.TestCase):
    def test_each_player_s_crop_by_its_slot(self) -> None:
        data: bytes = struct.pack(CROPS_FORMAT, True) + struct.pack(CROP_FORMAT, 1, 7, 0.5, 0.25, 0.5, 0.125)
        self.assertEqual(unpack_crops(data), (True, [CameraCrop(1, 7, Rect(0.25, 0.1875, 0.5, 0.125))]))

    def test_a_frame_not_cut_names_its_players_without_a_box(self) -> None:
        player: bytes = struct.pack(CROP_FORMAT, 1, 7, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual(unpack_crops(struct.pack(CROPS_FORMAT, False) + player), (False, [CameraCrop(1, 7, None)]))
        self.assertEqual(unpack_crops(struct.pack(CROPS_FORMAT, True)), (True, []))


class CropScriptTest(unittest.TestCase):
    """The Script run here, its messages faked: whom it crops, frame by frame."""

    def crops(self, frames: list[list], max_players: int = 2) -> list[list[tuple[int, int]]]:
        """Each frame's players as (slot, device id), every frame of them cut."""
        lists = self.lists(frames, max_players)
        self.assertTrue(all(cut for cut, _ in lists))
        return [[(slot, device_id) for slot, device_id, *_ in players] for _, players in lists]

    def lists(self, frames: list[list], max_players: int = 2) -> list[tuple[bool, list[tuple]]]:
        """Each frame's list, whether it is cut and its players, of the messages that wait before it: settings and
        tracklets."""
        inputs = {name: FakeInput() for name in (FRAMES, SETTINGS, TRACKLETS, LAST_POSES)}
        ahead = iter(frames)
        frame = MagicMock(**{'getWidth.return_value': FRAME[0], 'getHeight.return_value': FRAME[1]})

        def next_frame():
            for message in next(ahead):
                inputs[TRACKLETS if hasattr(message, 'tracklets') else message.input].waiting.append(message)
            return frame
        inputs[FRAMES].get = next_frame
        sent: list[tuple[bool, list[tuple]]] = []

        def on_crops(crops) -> None:
            data: bytes = crops.setData.call_args[0][0]
            cut, = struct.unpack_from(CROPS_FORMAT, data)
            sent.append((cut, list(struct.iter_unpack(CROP_FORMAT, data[struct.calcsize(CROPS_FORMAT):]))))
        outputs: dict = defaultdict(MagicMock)
        outputs[CROPS].send = on_crops
        errors: list[str] = []
        node = SimpleNamespace(inputs=inputs, outputs=outputs, error=errors.append)
        exec(crop_script(*CROP, dai.ImgFrame.Type.BGR888i, 0, max_players),
             {'node': node, 'Tracklet': dai.Tracklet, 'Buffer': MagicMock, 'ImageManipConfig': MagicMock(),
              'RotatedRect': MagicMock(), 'Point2f': MagicMock(), 'Size2f': MagicMock(), 'ImgFrame': MagicMock()})
        self.assertEqual(errors, [''])              # the frames ran out, and nothing else went wrong
        self.assertEqual(len(outputs[CROP_FRAMES].send.call_args_list), sum(len(each) for cut, each in sent if cut))
        return sent

    def test_every_interval_th_frame_is_cut_and_the_others_list_their_players(self) -> None:
        found = tracklets(0.0, tracklet(1))
        sent = self.lists([[gates(tracker_settings(), PoseCropSettings(interval=2)), found], [], [], []])
        self.assertEqual([cut for cut, _ in sent], [True, False, True, False])
        self.assertEqual([[(slot, device_id) for slot, device_id, *_ in players] for _, players in sent], [[(0, 1)]] * 4)
        self.assertEqual(sent[1][1][0][2:], (0.0,) * 4)

    def test_a_changed_padding_changes_the_next_crop(self) -> None:
        found = tracklets(0.0, tracklet(1))
        tracker = tracker_settings()
        sent = self.lists([[gates(tracker), found], [gates(tracker, PoseCropSettings(padding=0.5))]])
        heights = [players[0][5] for _, players in sent]
        self.assertAlmostEqual(heights[0], 0.7 * 1.25, places=5)
        self.assertAlmostEqual(heights[1], 0.7 * 1.5, places=5)

    def test_the_picked_players_of_the_last_tracklets_in_every_frame(self) -> None:
        found = tracklets(0.0, tracklet(1), tracklet(2, age=20), tracklet(3, x=0.0))
        self.assertEqual(self.crops([[gates(tracker_settings()), found], []]), [[(0, 2), (1, 1)]] * 2)

    def test_nobody_before_the_gates(self) -> None:
        found = tracklets(0.0, tracklet(1))
        self.assertEqual(self.crops([[found], [gates(tracker_settings()), found]]), [[], [(0, 1)]])

    def test_new_gates_hold_from_the_next_tracklets(self) -> None:
        wide = tracker_settings()
        wide.enter.center = 0.4
        off_center = tracklets(0.0, tracklet(1, x=0.0))
        self.assertEqual(self.crops([[gates(tracker_settings()), off_center], [gates(wide), off_center]]), [[], [(0, 1)]])

    def test_a_lost_player_is_cropped_and_keeps_its_slot_until_the_timeout(self) -> None:
        start = [gates(tracker_settings()), tracklets(0.0, tracklet(1))]
        lost = [tracklets(1.0, tracklet(1, LOST), tracklet(2))]
        late = [tracklets(2.5, tracklet(1, LOST), tracklet(2))]
        after = [tracklets(2.6, tracklet(1, LOST), tracklet(2))]
        self.assertEqual(self.crops([start, lost, late, after], max_players=1), [[(0, 1)], [(0, 1)], [], [(0, 2)]])

    def test_a_lost_player_is_cut_around_its_last_pose_and_a_found_one_at_its_box(self) -> None:
        points = [0.5, 0.4, 0.9, 0.6, 0.8, 0.5, -1.0, -1.0, 0.0] + [0.55, 0.5, 0.1] * (NUM_KEYPOINTS - 3)
        found = [gates(tracker_settings()), tracklets(0.0, tracklet(1)), gathered(0, 1, points)]
        lost = [tracklets(0.1, tracklet(1, LOST, x=0.0))]
        sent = self.lists([found, lost, [gathered(0, 1, None)], [tracklets(0.2, tracklet(1))]])
        x, y, _, height = zip(*[players[0][2:] for _, players in sent])
        np.testing.assert_allclose(x, (0.5, 0.55, 0.55, 0.5), atol=1e-6)        # a frame not cut changes nothing
        np.testing.assert_allclose(y, (0.55, 0.6, 0.6, 0.55), atol=1e-6)
        np.testing.assert_allclose(height, (0.7 * 1.25, 0.4 * 1.25, 0.4 * 1.25, 0.7 * 1.25), atol=1e-6)

    def test_a_lost_player_without_a_pose_of_its_own_is_cut_at_its_last_box(self) -> None:
        points = [0.1, 0.1, 0.9] * NUM_KEYPOINTS
        for poses in ([], [gathered(0, 7, points)], [gathered(0, 1, [-1.0, -1.0, 0.0] * NUM_KEYPOINTS)]):
            sent = self.lists([[gates(tracker_settings()), tracklets(0.0, tracklet(1)), *poses],
                               [tracklets(0.1, tracklet(1, LOST, x=0.0))]])
            np.testing.assert_allclose(sent[1][1][0][2:4], (0.5, 0.55), atol=1e-6)

    def test_a_track_enters_the_delay_after_its_first_frame_seen_before_the_gates_or_after(self) -> None:
        late = [gates(tracker_settings(0.05)), tracklets(0.04, tracklet(1), tracklet(2))]
        self.assertEqual(self.crops([[tracklets(0.0, tracklet(1))], late, [tracklets(0.06, tracklet(1), tracklet(2))],
                                     [tracklets(0.1, tracklet(1), tracklet(2))]]),
                         [[], [], [(0, 1)], [(0, 1), (1, 2)]])

    def test_a_track_gone_without_removed_waits_again_under_the_same_id(self) -> None:
        start = [gates(tracker_settings(0.05)), tracklets(0.0, tracklet(1))]
        for gone in (tracklets(0.04), tracklets(0.04, tracklet(2, x=0.0))):
            self.assertEqual(self.crops([start, [gone], [tracklets(0.08, tracklet(1))], [tracklets(0.14, tracklet(1))]]),
                             [[], [], [], [(0, 1)]])

    def test_every_message_between_two_frames_is_seen(self) -> None:
        start = [gates(tracker_settings(0.05)), tracklets(0.0, tracklet(1)), tracklets(0.06, tracklet(1))]
        both = [tracklets(0.1, tracklet(1, REMOVED)), tracklets(0.2, tracklet(1, NEW, age=0))]    # its id has a new holder
        self.assertEqual(self.crops([start, both]), [[(0, 1)], []])


if __name__ == '__main__':
    unittest.main()
