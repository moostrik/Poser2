"""The perception monitor's colors of the boxes: green found, red lost, grey without a player."""

import unittest

from modules.camera import CameraTracklet, TrackingStatus
from modules.render.shared.perception_monitor_layer import FOUND, LOST, NOBODY, tracklet_color
from modules.tracker import Tracklet
from modules.utils import Color, Rect


def color(track: TrackingStatus, held: TrackingStatus | None, track_id: int = 0) -> Color:
    """The color of a camera's track at `track`, its player at `held`, None without one."""
    tracklet = CameraTracklet(0, 7, track, Rect(0.4, 0.2, 0.2, 0.7), 10, 1.0)
    player: Tracklet[None] | None = None
    if held is not None:
        player = Tracklet(cam_id=0, track_id=track_id, device_id=7, status=held, timestamp=1.0, created_at=1.0, last_active=1.0)
    return tracklet_color(tracklet, player)


class TrackletColorTest(unittest.TestCase):
    def test_a_box_that_is_no_player_is_grey(self) -> None:
        for track in (TrackingStatus.NEW, TrackingStatus.TRACKED, TrackingStatus.LOST):
            self.assertIs(color(track, None), NOBODY)

    def test_a_found_player_s_box_is_green_whatever_the_slot(self) -> None:
        for track_id in (0, 1, 2):
            self.assertIs(color(TrackingStatus.TRACKED, TrackingStatus.TRACKED, track_id), FOUND)
        self.assertIs(color(TrackingStatus.NEW, TrackingStatus.NEW), FOUND)

    def test_a_lost_player_s_box_is_red(self) -> None:
        self.assertIs(color(TrackingStatus.LOST, TrackingStatus.TRACKED), LOST)
        self.assertIs(color(TrackingStatus.LOST, TrackingStatus.LOST), LOST)
        self.assertIs(color(TrackingStatus.TRACKED, TrackingStatus.LOST), LOST)     # outside the stay area


if __name__ == '__main__':
    unittest.main()
