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

from modules.camera.oak4.models import POSE_CROP_PADDING
from modules.camera.oak4.pose_crop import CROP_FORMAT, CROP_FRAMES, CROPS, FRAMES, GATES, TRACKLETS, crop_rectangle, \
    crop_script, pack_gates
from modules.tracker import PerCamTrackerSettings
from modules.utils import Rect

FRAME: tuple[int, int] = (992, 800)
CROP: tuple[int, int] = (192, 256)
BOXES: list[Rect] = [Rect(0.35, 0.15, 0.2, 0.8),        # standing: the height counts
                     Rect(0.1, 0.5, 0.7, 0.2),          # arms out: the width counts
                     Rect(0.77, 0.14, 0.23, 0.86),      # at the frame's edge, its crop past it
                     Rect(0.0, 0.0, 1.0, 1.0),
                     Rect(0.5, 0.5, 0.01, 0.015)]


def rectangle(box: Rect) -> tuple[float, float, float, float]:
    return crop_rectangle(box.x, box.y, box.x + box.width, box.y + box.height, *FRAME, *CROP, POSE_CROP_PADDING)


class CropRectangleTest(unittest.TestCase):
    def test_it_is_the_pc_s(self) -> None:
        for box in BOXES:
            with self.subTest(box=box):
                padded = box.zoom(1.0 + POSE_CROP_PADDING).denormalized(Rect(0.0, 0.0, *map(float, FRAME)))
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
                                                     POSE_CROP_PADDING), rectangle(box))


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


def gates(settings: PerCamTrackerSettings):
    return SimpleNamespace(getData=lambda: pack_gates(settings))


class CropScriptTest(unittest.TestCase):
    """The Script run here, its messages faked: whom it crops, frame by frame."""

    def crops(self, frames: list[list], max_players: int = 2) -> list[list[tuple[int, int]]]:
        """Each frame's crops as (slot, device id), of the messages that wait before it: gates and tracklets."""
        inputs = {name: FakeInput() for name in (FRAMES, GATES, TRACKLETS)}
        ahead = iter(frames)
        frame = MagicMock(**{'getWidth.return_value': FRAME[0], 'getHeight.return_value': FRAME[1]})

        def next_frame():
            for message in next(ahead):
                inputs[TRACKLETS if hasattr(message, 'tracklets') else GATES].waiting.append(message)
            return frame
        inputs[FRAMES].get = next_frame
        sent: list[list[tuple[int, int]]] = []

        def on_crops(crops) -> None:
            sent.append([(slot, device_id) for slot, device_id, *_ in struct.iter_unpack(CROP_FORMAT, crops.setData.call_args[0][0])])
        outputs: dict = defaultdict(MagicMock)
        outputs[CROPS].send = on_crops
        errors: list[str] = []
        node = SimpleNamespace(inputs=inputs, outputs=outputs, error=errors.append)
        exec(crop_script(*CROP, dai.ImgFrame.Type.BGR888i, 0, max_players),
             {'node': node, 'Tracklet': dai.Tracklet, 'Buffer': MagicMock, 'ImageManipConfig': MagicMock(),
              'RotatedRect': MagicMock(), 'Point2f': MagicMock(), 'Size2f': MagicMock(), 'ImgFrame': MagicMock()})
        self.assertEqual(errors, [''])              # the frames ran out, and nothing else went wrong
        self.assertEqual(len(outputs[CROP_FRAMES].send.call_args_list), sum(len(each) for each in sent))
        return sent

    def test_the_picked_players_of_the_last_tracklets_in_every_frame(self) -> None:
        found = tracklets(0.0, tracklet(1), tracklet(2, age=20), tracklet(3, x=0.0))
        self.assertEqual(self.crops([[gates(PerCamTrackerSettings()), found], []]), [[(0, 2), (1, 1)]] * 2)

    def test_nobody_before_the_gates(self) -> None:
        found = tracklets(0.0, tracklet(1))
        self.assertEqual(self.crops([[found], [gates(PerCamTrackerSettings()), found]]), [[], [(0, 1)]])

    def test_new_gates_hold_from_the_next_tracklets(self) -> None:
        wide = PerCamTrackerSettings(add_center_threshold=0.4)
        off_center = tracklets(0.0, tracklet(1, x=0.0))
        self.assertEqual(self.crops([[gates(PerCamTrackerSettings()), off_center], [gates(wide), off_center]]), [[], [(0, 1)]])

    def test_a_lost_player_is_not_cropped_and_keeps_its_slot_until_the_timeout(self) -> None:
        start = [gates(PerCamTrackerSettings()), tracklets(0.0, tracklet(1))]
        lost = [tracklets(1.0, tracklet(1, LOST), tracklet(2))]
        late = [tracklets(2.5, tracklet(1, LOST), tracklet(2))]
        after = [tracklets(2.6, tracklet(1, LOST), tracklet(2))]
        self.assertEqual(self.crops([start, lost, late, after], max_players=1), [[(0, 1)], [], [], [(0, 2)]])

    def test_every_message_between_two_frames_is_seen(self) -> None:
        start = [gates(PerCamTrackerSettings()), tracklets(0.0, tracklet(1))]
        both = [tracklets(0.1, tracklet(1, REMOVED)), tracklets(0.2, tracklet(1, NEW, age=0))]    # its id has a new holder
        self.assertEqual(self.crops([start, both]), [[(0, 1)], []])


if __name__ == '__main__':
    unittest.main()
