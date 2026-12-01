"""The tracklets' straightening in the upload, written once for both uploaders: a tracklet message straightened and
mirrored as the frame it was found in, by capture time; on plain CPU, no device."""

import unittest

import numpy as np

from modules.camera import CameraCrop, CameraCrops, CameraFrame, CameraPose, CameraPoses, CameraTracklet, CameraTracklets, FrameType, TrackingStatus, Reprojection, \
    corrected_roi, rotation_reprojection, straight_image
from modules.utils import Rect

from ..tracklet_straightening import NOTED, TrackletStraightening, straightened_tracklets
from .test_map_mesh import shifted

BOX: Rect = Rect(0.1, 0.2, 0.3, 0.4)
SHIFT: Reprojection = shifted((64, 48), 0.25)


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

    def test_pose_crops_take_their_own_frame_s_straightening(self) -> None:
        self.straightening.note(frame(1.0, reprojection=SHIFT, mirror=True))
        self.straightening.note(frame(2.0))
        for timestamp, x in ((1.0, 0.35), (2.0, 0.1)):
            [crop, uncut] = self.straightening.straightened_crops(
                CameraCrops(0, timestamp, True, [CameraCrop(3, 7, BOX), CameraCrop(4, 8, None)])).crops
            assert crop.box is not None
            self.assertEqual((crop.track_id, crop.device_id, uncut), (3, 7, CameraCrop(4, 8, None)))
            self.assertAlmostEqual(crop.box.x, x)           # shifted to 0.35, its mirror there too

    def test_poses_are_straightened_first_then_mirrored_as_their_own_frame(self) -> None:
        self.straightening.note(frame(1.0, reprojection=SHIFT, mirror=True))
        self.straightening.note(frame(2.0))
        points = np.full((17, 3), (0.1, 0.5, 0.9), dtype=np.float32)
        for timestamp, x in ((1.0, 1.0 - 0.35), (2.0, 0.1)):
            [pose] = self.straightening.straightened_poses(CameraPoses(0, timestamp, [CameraPose(3, points)])).poses
            self.assertEqual(pose.track_id, 3)
            np.testing.assert_array_almost_equal(pose.keypoints, np.full((17, 3), (x, 0.5, 0.9)))

    def test_tracklets_straightened_already_and_a_camera_without_frames_pass(self) -> None:
        message = tracklets(1.0, straightened=True)
        self.assertIs(self.straightening.straightened(message), message)
        self.assertEqual(self.straightening.straightened(tracklets(1.0)).tracklets[0].roi, BOX)


def message(roi: Rect) -> CameraTracklets:
    tracklet = CameraTracklet(cam_id=0, id=3, status=TrackingStatus.TRACKED, roi=roi, age=5, timestamp=2.0)
    return CameraTracklets(cam_id=0, timestamp=2.0, tracklets=[tracklet], arrival=2.03)


class StraightenedTrackletsTest(unittest.TestCase):
    def test_the_box_is_straightened_as_corrected_roi_does(self) -> None:
        roi = Rect(0.1, 0.2, 0.3, 0.4)
        result = straightened_tracklets(message(roi), SHIFT, False)
        self.assertEqual(result.tracklets[0].roi, corrected_roi(roi, SHIFT))
        self.assertTrue(result.straightened)

    def test_straightened_first_then_mirrored(self) -> None:
        result = straightened_tracklets(message(Rect(0.1, 0.2, 0.3, 0.4)), SHIFT, True)
        self.assertAlmostEqual(result.tracklets[0].roi.x, 1.0 - 0.35 - 0.3)

    def test_turned_and_mirrored_as_the_image_is(self) -> None:
        """A box and a keypoint land where `straight_image` puts the pixels under them, for every rotation and mirror."""
        height, width = 20, 40
        roi = Rect(0.1, 0.2, 0.3, 0.4)
        point = np.full((17, 3), (5.5 / 40, 12.5 / 20, 0.9), dtype=np.float32)      # the center of pixel (12, 5)
        image = np.zeros((height, width), dtype=np.uint8)
        image[int(roi.y * height):int((roi.y + roi.height) * height), int(roi.x * width):int((roi.x + roi.width) * width)] = 1
        image[int(point[0, 1] * height), int(point[0, 0] * width)] = 2
        for rotation in (0, 90, 180, 270):
            for mirror in (False, True):
                flags = (rotation, mirror)
                reprojection = rotation_reprojection((width, height), rotation)
                turned = CameraFrame(0, FrameType.VIDEO, image, 0.0, reprojection=reprojection, mirror=mirror)
                oriented = straight_image(turned)
                h, w = oriented.shape
                box = straightened_tracklets(message(roi), reprojection, mirror).tracklets[0].roi
                straightening = TrackletStraightening()
                straightening.note(turned)
                [pose] = straightening.straightened_poses(CameraPoses(0, 0.0, [CameraPose(0, point)])).poses
                rows, columns = np.nonzero(oriented == 1)
                self.assertAlmostEqual(box.x, columns.min() / w, msg=flags)
                self.assertAlmostEqual(box.y, rows.min() / h, msg=flags)
                self.assertAlmostEqual(box.width, (columns.max() + 1 - columns.min()) / w, msg=flags)
                self.assertAlmostEqual(box.height, (rows.max() + 1 - rows.min()) / h, msg=flags)
                x, y = pose.keypoints[0, :2]
                # the keypoint's pixel center, (column + 0.5) / width: within the pixel it marks
                self.assertEqual(oriented[min(int(y * h), h - 1), min(int(x * w), w - 1)], 2, msg=flags)

    def test_the_rest_of_the_message_stays(self) -> None:
        source = message(Rect(0.1, 0.2, 0.3, 0.4))
        result = straightened_tracklets(source, None, False)
        self.assertEqual((result.cam_id, result.timestamp, result.arrival), (0, 2.0, 2.03))
        self.assertEqual((result.tracklets[0].id, result.tracklets[0].age), (3, 5))
        self.assertEqual(result.tracklets[0].roi, source.tracklets[0].roi)
        self.assertFalse(source.straightened)


if __name__ == '__main__':
    unittest.main()
