"""The tracklets' straightening in the upload, written once for both uploaders: a tracklet message straightened and
mirrored as the frame it was found in, by capture time; on plain CPU, no device."""

import unittest

import numpy as np

from modules.camera import CameraFrame, CameraTracklet, CameraTracklets, FrameType, TrackingStatus
from modules.utils import Rect

from ..tracklet_straightening import NOTED, TrackletStraightening
from .test_map_mesh import shifted

BOX: Rect = Rect(0.1, 0.2, 0.3, 0.4)


def tracklets(timestamp: float, straightened: bool = False) -> CameraTracklets:
    tracklet = CameraTracklet(cam_id=0, id=1, status=TrackingStatus.TRACKED, roi=BOX, age=1, timestamp=timestamp)
    return CameraTracklets(0, timestamp, [tracklet], straightened=straightened)


def frame(timestamp: float, **kwargs) -> CameraFrame:
    return CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), timestamp, **kwargs)


class TrackletStraighteningTest(unittest.TestCase):
    def setUp(self) -> None:
        self.straightening = TrackletStraightening()

    def test_tracklets_take_their_own_frame_s_straightening(self) -> None:
        self.straightening.note(frame(1.0, reprojection=shifted((64, 48), 0.25)))
        self.straightening.note(frame(2.0, mirror=True))
        self.assertAlmostEqual(self.straightening.straightened(tracklets(1.0)).tracklets[0].roi.x, 0.35)   # shifted
        self.assertAlmostEqual(self.straightening.straightened(tracklets(2.0)).tracklets[0].roi.x, 0.6)    # mirrored

    def test_a_frame_no_longer_noted_takes_the_newest(self) -> None:
        self.straightening.note(frame(1.0))
        for index in range(NOTED):
            self.straightening.note(frame(2.0 + index, mirror=True))
        self.assertAlmostEqual(self.straightening.straightened(tracklets(1.0)).tracklets[0].roi.x, 0.6)

    def test_a_frame_straight_already_hands_them_on_as_they_are(self) -> None:
        self.straightening.note(frame(1.0))                 # straightened on the device: no reprojection, no mirror
        handed = self.straightening.straightened(tracklets(1.0))
        self.assertEqual(handed.tracklets[0].roi, BOX)
        self.assertTrue(handed.straightened)

    def test_tracklets_straightened_already_and_a_camera_without_frames_pass(self) -> None:
        message = tracklets(1.0, straightened=True)
        self.assertIs(self.straightening.straightened(message), message)
        self.assertEqual(self.straightening.straightened(tracklets(1.0)).tracklets[0].roi, BOX)


if __name__ == '__main__':
    unittest.main()
