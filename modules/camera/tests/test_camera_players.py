"""A camera's players as its crop lists hold them: when a player starts, is found, lost and ends."""

import unittest

from modules.camera import CameraCrop, CameraPlayers, CameraTracklet, TrackingStatus, named_tracklets
from modules.utils import Rect

NEW, TRACKED, LOST, REMOVED = TrackingStatus.NEW, TrackingStatus.TRACKED, TrackingStatus.LOST, TrackingStatus.REMOVED
BOX: Rect = Rect(0.4, 0.2, 0.2, 0.7)


def tracklet(device_id: int, status: TrackingStatus = TRACKED, timestamp: float = 0.0, x: float = 0.4) -> CameraTracklet:
    return CameraTracklet(cam_id=0, id=device_id, status=status, roi=Rect(x, 0.2, 0.2, 0.7), age=10, timestamp=timestamp)


def crop(slot: int, device_id: int) -> CameraCrop:
    return CameraCrop(slot, device_id, BOX)


class CameraPlayersTest(unittest.TestCase):
    def setUp(self) -> None:
        self.players = CameraPlayers()

    def statuses(self, tracklets: list[CameraTracklet], crops: list[CameraCrop] | None) -> dict[int, tuple[int, TrackingStatus]]:
        return {slot: (p.device_id, p.status) for slot, p in self.players.update(tracklets, crops).items()}

    def test_the_slots_are_the_crop_list_s(self) -> None:
        self.assertEqual(self.statuses([tracklet(5), tracklet(8)], [crop(1, 8)]), {1: (8, NEW)})
        self.assertEqual(self.statuses([tracklet(5), tracklet(8)], [crop(0, 5), crop(1, 8)]),
                         {0: (5, NEW), 1: (8, TRACKED)})

    def test_a_held_player_whose_track_is_lost_is_lost_at_its_last_box_and_found_again(self) -> None:
        self.statuses([tracklet(5)], [crop(0, 5)])
        lost = self.players.update([tracklet(5, LOST, 0.1, x=0.1)], [crop(0, 5)])[0]
        self.assertEqual((lost.status, lost.roi.x, lost.last_active), (LOST, 0.4, 0.0))
        found = self.players.update([tracklet(5, TRACKED, 0.2)], [crop(0, 5)])[0]
        self.assertEqual((found.status, found.created_at, found.last_active), (TRACKED, 0.0, 0.2))

    def test_a_slot_that_leaves_the_list_ends_its_player_once(self) -> None:
        self.statuses([tracklet(5)], [crop(0, 5)])
        self.assertEqual(self.statuses([tracklet(5, LOST)], []), {0: (5, REMOVED)})
        self.assertEqual(self.statuses([tracklet(5, LOST)], []), {})

    def test_a_slot_given_to_another_ends_its_player_before_it_takes_the_other(self) -> None:
        self.statuses([tracklet(5)], [crop(0, 5)])
        self.assertEqual(self.statuses([tracklet(6)], [crop(0, 6)]), {0: (5, REMOVED)})
        self.assertEqual(self.statuses([tracklet(6)], [crop(0, 6)]), {0: (6, NEW)})

    def test_a_frame_whose_list_was_lost_changes_nobody(self) -> None:
        self.statuses([tracklet(5)], [crop(0, 5)])
        self.assertEqual(self.statuses([], None), {0: (5, NEW)})
        self.assertEqual(self.statuses([tracklet(5)], [crop(0, 5)]), {0: (5, TRACKED)})

    def test_a_clear_holds_nobody(self) -> None:
        self.statuses([tracklet(5)], [crop(0, 5)])
        self.players.clear()
        self.assertEqual(self.statuses([tracklet(5)], [crop(0, 5)]), {0: (5, NEW)})

    def test_the_tracklets_are_named_by_the_list(self) -> None:
        named = named_tracklets([tracklet(5), tracklet(8)], [crop(1, 8)])
        self.assertEqual([t.track_id for t in named], [None, 1])


if __name__ == '__main__':
    unittest.main()
