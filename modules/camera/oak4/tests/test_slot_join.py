"""The two-model chain's join: a tracklet gets its player's slot of the frame's crop list, whichever of the two streams
arrives second; the frames go out in capture order, each once nothing it waits for may still come. Runs on a depthai 3
install."""

import unittest

from modules.camera import CameraCrop, CameraTracklet, TrackingStatus
from modules.camera.oak4.slot_join import SlotJoin
from modules.utils import Rect

BOX: Rect = Rect(0.0, 0.0, 0.1, 0.1)


def tracklet(id: int) -> CameraTracklet:
    return CameraTracklet(cam_id=0, id=id, status=TrackingStatus.TRACKED, roi=BOX, age=1, timestamp=0.0)


def crop(device_id: int, slot: int = 0, cut: bool = True) -> CameraCrop:
    return CameraCrop(slot, device_id, BOX if cut else None)


class SlotJoinTest(unittest.TestCase):
    def setUp(self) -> None:
        self.counts: list[int] = []

    def test_the_tracklet_takes_the_slot_of_its_player(self) -> None:
        join = SlotJoin(on_dropped=self.counts.append)
        self.assertEqual(join.put_tracklets(7, 0.7, [tracklet(2), tracklet(1), tracklet(9)]), [])
        [(timestamp, joined)] = join.put_crops(7, 0.7, [crop(1), crop(2, 1), crop(5, 2)])
        self.assertEqual((timestamp, [t.id for t in joined]), (0.7, [2, 1, 9]))
        self.assertEqual([t.track_id for t in joined], [1, 0, None])    # 9 is nobody's
        self.assertEqual(join.frames, {})

    def test_a_frame_whose_crops_are_not_cut_names_its_slots_and_counts_none(self) -> None:
        join = SlotJoin(on_dropped=self.counts.append)
        join.put_tracklets(1, 0.1, [tracklet(1)])
        [(_, joined)] = join.put_crops(1, 0.1, [crop(1, cut=False)])
        self.assertEqual(([t.track_id for t in joined], sum(self.counts)), ([0], 0))

    def test_crops_first(self) -> None:
        join = SlotJoin(on_dropped=self.counts.append)
        self.assertEqual(join.put_crops(1, 0.1, [crop(1)]), [])
        [(timestamp, joined)] = join.put_tracklets(1, 0.1, [tracklet(1)])
        self.assertEqual((timestamp, joined[0].track_id), (0.1, 0))

    def test_a_frame_whose_crops_were_overtaken_goes_out_at_once_without_slots_and_counts_one(self) -> None:
        join = SlotJoin(on_dropped=self.counts.append)
        join.put_tracklets(1, 0.1, [tracklet(1)])
        join.put_tracklets(2, 0.2, [tracklet(1)])
        out = join.put_crops(2, 0.2, [crop(1)])
        self.assertEqual([(t, [tr.track_id for tr in tracklets]) for t, tracklets in out], [(0.1, [None]), (0.2, [0])])
        self.assertEqual(self.counts, [1])

    def test_a_frame_whose_tracklets_were_overtaken_goes_out_with_nothing_and_counts_none(self) -> None:
        join = SlotJoin(on_dropped=self.counts.append)
        join.put_crops(1, 0.1, [])
        join.put_crops(2, 0.2, [])
        self.assertEqual([t for t, _ in join.put_tracklets(2, 0.2, [])], [0.2])
        self.assertEqual((sum(self.counts), join.frames), (0, {}))

    def test_a_frame_goes_out_once_its_other_stream_is_silent_for_too_long(self) -> None:
        join = SlotJoin(keep=2, on_dropped=self.counts.append)
        out = [each for seq in range(1, 5) for each in join.put_tracklets(seq, seq / 10, [tracklet(1)])]
        self.assertEqual([t for t, _ in out], [0.1])    # frame 1 is older than 2 newer ones
        self.assertEqual((sum(self.counts), set(join.frames)), (1, {2, 3, 4}))

    def test_a_half_after_its_frame_went_out_is_turned_away(self) -> None:
        join = SlotJoin(on_dropped=self.counts.append)
        join.put_tracklets(1, 0.1, [])
        join.put_crops(4, 0.4, [])                      # frame 1 goes out without slots
        self.assertEqual(join.put_crops(1, 0.1, []), [])
        self.assertEqual((sum(self.counts), set(join.frames)), (1, {4}))

    def test_a_half_before_clear_never_joins_the_frame_of_its_number_after_it(self) -> None:
        join = SlotJoin(on_dropped=self.counts.append)
        join.put_tracklets(3, 0.3, [])
        join.put_crops(9, 0.9, [])                      # frame 3 goes out
        join.put_tracklets(10, 1.0, [])
        join.clear()                                    # a new pipeline: frame 10's tracklets are left
        self.assertEqual(self.counts, [1, 1])            # each increase
        self.assertEqual(join.put_tracklets(3, 1.8, []), [])           # a number gone out before the clear is not too late
        self.assertEqual(len(join.put_crops(3, 1.8, [])), 1)
        self.assertEqual(join.put_tracklets(9, 2.0, []), [])           # the new pipeline's frame 9 waits for its own crops
        self.assertEqual(set(join.frames), {9})


if __name__ == '__main__':
    unittest.main()
