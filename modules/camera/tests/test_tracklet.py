"""`straightened_tracklets`: a camera's tracklets moved into the frame the uploader makes, straightened, then
mirrored."""

import unittest

import numpy as np

from modules.camera import CameraFrame, CameraTracklet, CameraTracklets, FrameType, TrackingStatus, straightened_tracklets, \
    mount_reprojection, straight_image, straight_corners
from modules.camera.geometry import FlatLens, PerspectiveReprojection, corrected_roi
from modules.utils import Rect


def shifted(dx: float, dy: float) -> PerspectiveReprojection:
    """A reprojection that moves the picture by (`dx`, `dy`) of the frame."""
    lens = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
    view = lens.copy()
    view[:2, 2] += (dx * 64.0, dy * 48.0)
    return PerspectiveReprojection(FlatLens(lens), (64, 48), view, source_size=(64, 48))


SHIFT: PerspectiveReprojection = shifted(0.25, 0.0)


def message(roi: Rect, keypoints: np.ndarray | None = None) -> CameraTracklets:
    tracklet = CameraTracklet(cam_id=0, id=3, status=TrackingStatus.TRACKED, roi=roi, age=5, timestamp=2.0, keypoints=keypoints)
    return CameraTracklets(cam_id=0, timestamp=2.0, tracklets=[tracklet], arrival=2.03)


class StraightenedTrackletsTest(unittest.TestCase):
    def test_the_box_is_straightened_as_corrected_roi_does(self) -> None:
        roi = Rect(0.1, 0.2, 0.3, 0.4)
        result = straightened_tracklets(message(roi), SHIFT, False)
        self.assertEqual(result.tracklets[0].roi, corrected_roi(roi, SHIFT))
        self.assertTrue(result.straightened)

    def test_straightened_first_then_mirrored(self) -> None:
        points = np.array([[0.1, 0.5, 0.9]], dtype=np.float32)
        result = straightened_tracklets(message(Rect(0.1, 0.2, 0.3, 0.4), points), SHIFT, True)
        roi = result.tracklets[0].roi
        self.assertAlmostEqual(roi.x, 1.0 - 0.35 - 0.3)
        keypoints = result.tracklets[0].keypoints
        assert keypoints is not None
        np.testing.assert_array_almost_equal(keypoints, [[1.0 - 0.35, 0.5, 0.9]])

    def test_turned_and_mirrored_as_the_image_is(self) -> None:
        """A box and a keypoint land where `straight_image` puts the pixels under them, for every mount and mirror."""
        height, width = 20, 40
        roi = Rect(0.1, 0.2, 0.3, 0.4)
        point = np.array([[5.5 / 40, 12.5 / 20, 0.9]], dtype=np.float32)      # the center of pixel (12, 5)
        image = np.zeros((height, width), dtype=np.uint8)
        image[int(roi.y * height):int((roi.y + roi.height) * height), int(roi.x * width):int((roi.x + roi.width) * width)] = 1
        image[int(point[0, 1] * height), int(point[0, 0] * width)] = 2
        for mount in (0, 90, 180, 270):
            for mirror in (False, True):
                flags = (mount, mirror)
                reprojection = mount_reprojection((width, height), mount)
                oriented = straight_image(CameraFrame(0, FrameType.VIDEO, image, 0.0, reprojection=reprojection, mirror=mirror))
                h, w = oriented.shape
                result = straightened_tracklets(message(roi, point), reprojection, mirror).tracklets[0]
                box = result.roi
                rows, columns = np.nonzero(oriented == 1)
                self.assertAlmostEqual(box.x, columns.min() / w, msg=flags)
                self.assertAlmostEqual(box.y, rows.min() / h, msg=flags)
                self.assertAlmostEqual(box.width, (columns.max() + 1 - columns.min()) / w, msg=flags)
                self.assertAlmostEqual(box.height, (rows.max() + 1 - rows.min()) / h, msg=flags)
                assert result.keypoints is not None
                x, y = result.keypoints[0, :2]
                # the keypoint's pixel center, (column + 0.5) / width: within the pixel it marks
                self.assertEqual(oriented[min(int(y * h), h - 1), min(int(x * w), w - 1)], 2, msg=flags)

    def test_the_rest_of_the_message_stays(self) -> None:
        source = message(Rect(0.1, 0.2, 0.3, 0.4))
        result = straightened_tracklets(source, None, False)
        self.assertEqual((result.cam_id, result.timestamp, result.arrival), (0, 2.0, 2.03))
        self.assertEqual((result.tracklets[0].id, result.tracklets[0].age), (3, 5))
        self.assertEqual(result.tracklets[0].roi, source.tracklets[0].roi)
        self.assertFalse(source.straightened)


class SourceSizeTest(unittest.TestCase):
    """A straight image of another size than its source through the mount, as the OAK-D's warp at HOST makes: the
    points move by the source's own size."""

    def test_a_source_half_the_straight_size_keeps_its_points(self) -> None:
        source, size = (64, 48), (128, 96)
        lens = np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]])
        doubled = PerspectiveReprojection(FlatLens(lens), size, lens * np.array([[2.0], [2.0], [1.0]]),
                                          source_size=source)
        roi = Rect(0.1, 0.2, 0.3, 0.4)
        moved = corrected_roi(roi, doubled)
        for a, b in ((moved.x, roi.x), (moved.y, roi.y), (moved.width, roi.width), (moved.height, roi.height)):
            self.assertAlmostEqual(a, b, places=6)
        frame = CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 0.0, reprojection=doubled)
        self.assertEqual(straight_image(frame).shape, (96, 128, 3))
        corners = straight_corners(frame)
        for point, (x, y) in zip((corners.top_left, corners.top_right, corners.bottom_right, corners.bottom_left), ((0, 0), (1, 0), (1, 1), (0, 1))):
            self.assertAlmostEqual(point.x, x, places=6)
            self.assertAlmostEqual(point.y, y, places=6)


if __name__ == '__main__':
    unittest.main()
