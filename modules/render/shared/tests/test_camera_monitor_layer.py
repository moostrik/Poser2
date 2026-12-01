"""The camera's monitor's colors of the boxes: the player's, dimmed while lost, grey without a player."""

import unittest

from modules.camera import CameraTracklet, TrackingStatus
from modules.render.shared.camera_monitor_layer import ALPHA, LOST_ALPHA, NOBODY, tracklet_color
from modules.tracker import Tracklet
from modules.utils import Color, Rect

COLORS: list[Color] = [Color(1.0, 0.0, 0.0), Color(0.0, 0.0, 1.0)]


def tracklet(status: TrackingStatus) -> CameraTracklet:
    return CameraTracklet(0, 7, status, Rect(0.4, 0.2, 0.2, 0.7), 10, 1.0)


def player(track_id: int | None, status: TrackingStatus) -> Tracklet[None]:
    return Tracklet(cam_id=0, track_id=track_id, device_id=7, status=status, timestamp=1.0, created_at=1.0, last_active=1.0)


class TrackletColorTest(unittest.TestCase):
    def color(self, track: TrackingStatus, held: Tracklet[None] | None) -> tuple[float, float, float, float]:
        return tracklet_color(tracklet(track), held, COLORS).to_tuple()

    def test_a_box_that_is_no_player_is_grey(self) -> None:
        self.assertEqual(self.color(TrackingStatus.TRACKED, None), NOBODY.to_tuple())
        self.assertEqual(self.color(TrackingStatus.TRACKED, player(None, TrackingStatus.TRACKED)), NOBODY.to_tuple())

    def test_a_player_s_box_takes_their_color(self) -> None:
        self.assertEqual(self.color(TrackingStatus.TRACKED, player(1, TrackingStatus.TRACKED)), (0.0, 0.0, 1.0, ALPHA))
        self.assertEqual(self.color(TrackingStatus.NEW, player(2, TrackingStatus.NEW)), (1.0, 0.0, 0.0, ALPHA))

    def test_a_lost_player_s_box_stays_in_its_color_dimmed(self) -> None:
        for track, held in ((TrackingStatus.LOST, TrackingStatus.TRACKED), (TrackingStatus.TRACKED, TrackingStatus.LOST)):
            self.assertEqual(self.color(track, player(1, held)), (0.0, 0.0, 1.0, LOST_ALPHA))


if __name__ == '__main__':
    unittest.main()
