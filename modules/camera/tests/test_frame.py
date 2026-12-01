"""`bgr_frame` converts an NV12 frame to BGR; `straight_image` and `straight_corners` apply the reprojection (a rotation's
exact turn, or a map) and the mirror in the contract's order, NV12 in its own layout, its chroma pairs kept pairs."""

import unittest

import cv2
import numpy as np

from modules.camera import CameraFrame, FlatLens, FrameType, PerspectiveReprojection, bgr_frame, rotation_reprojection, \
    straight_corners, straight_image, corrected_roi
from modules.utils import Rect


def _frame(image: np.ndarray, nv12: bool = False, rotation: int = 0, mirror: bool = False) -> CameraFrame:
    rows: int = image.shape[0] * 2 // 3 if nv12 else image.shape[0]
    return CameraFrame(0, FrameType.VIDEO, image, 0.0, nv12=nv12,
                       reprojection=rotation_reprojection((image.shape[1], rows), rotation), mirror=mirror,
                       straightened=False)


# 2 high, 3 wide: each pixel its own value
IMAGE: np.ndarray = np.array([[1, 2, 3],
                              [4, 5, 6]], dtype=np.uint8)


class StraightFrameTest(unittest.TestCase):
    def test_a_frame_says_whether_it_is_straight(self) -> None:
        with self.assertRaises(TypeError):
            CameraFrame(0, FrameType.VIDEO, IMAGE, 0.0)         # pyright: ignore[reportCallIssue]

    def test_a_straight_frame_with_a_reprojection_or_a_mirror_is_refused(self) -> None:
        CameraFrame(0, FrameType.VIDEO, IMAGE, 0.0, straightened=True)
        for way in ({'mirror': True}, {'reprojection': rotation_reprojection((3, 2), 90)}):
            with self.assertRaisesRegex(ValueError, 'a straight frame'):
                CameraFrame(0, FrameType.VIDEO, IMAGE, 0.0, straightened=True, **way)


class BgrFrameTest(unittest.TestCase):
    def test_a_bgr_or_gray_frame_is_handed_back_as_it_is(self) -> None:
        frame = _frame(IMAGE)
        self.assertIs(bgr_frame(frame), frame)

    def test_an_nv12_frame_becomes_bgr_with_its_reprojection_and_mirror_kept(self) -> None:
        bgr = np.zeros((4, 6, 3), np.uint8)
        bgr[:, :3] = (255, 0, 0)        # blue on the left, red on the right
        bgr[:, 3:] = (0, 0, 255)
        i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)        # Y, then U and V each a quarter
        y, u, v = i420[:4], i420[4:5].reshape(2, 3), i420[5:6].reshape(2, 3)
        nv12 = np.concatenate((y, np.stack((u, v), axis=-1).reshape(2, 6)))
        frame = _frame(nv12, nv12=True, rotation=90, mirror=True)
        converted = bgr_frame(frame)
        self.assertFalse(converted.nv12)
        self.assertIs(converted.reprojection, frame.reprojection)
        self.assertTrue(converted.mirror)
        self.assertEqual(converted.image.shape, (4, 6, 3))
        self.assertGreater(int(converted.image[0, 0, 0]), 200)     # blue stays left
        self.assertGreater(int(converted.image[0, 5, 2]), 200)     # red stays right
        self.assertEqual(straight_image(converted).shape, (6, 4, 3))


def _nv12(bgr: np.ndarray) -> np.ndarray:
    """`bgr` as NV12: the Y rows, then the U and V of each 2 x 2 block interleaved."""
    height, width = bgr.shape[:2]
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    u = i420[height:height + height // 4].reshape(height // 2, width // 2)
    v = i420[height + height // 4:].reshape(height // 2, width // 2)
    return np.concatenate((i420[:height], np.stack((u, v), axis=-1).reshape(height // 2, width)))


class StraightNv12Test(unittest.TestCase):
    def test_nv12_straight_is_bgr_straight_for_every_rotation_and_mirror(self) -> None:
        rng = np.random.default_rng(1)
        bgr = rng.integers(0, 256, (4, 8, 3), dtype=np.uint8).repeat(2, axis=0).repeat(2, axis=1)   # 8 x 16, flat blocks
        nv12 = _nv12(bgr)
        for rotation in (0, 90, 180, 270):
            for mirror in (False, True):
                frame = _frame(nv12, nv12=True, rotation=rotation, mirror=mirror)
                straight = straight_image(frame)
                expected = straight_image(bgr_frame(frame))
                np.testing.assert_array_equal(cv2.cvtColor(straight, cv2.COLOR_YUV2BGR_NV12), expected, str((rotation, mirror)))


class StraightImageTest(unittest.TestCase):
    def test_without_a_reprojection_or_mirror_the_image_is_the_frame_s(self) -> None:
        frame = _frame(IMAGE)
        self.assertIs(straight_image(frame), frame.image)

    def test_a_rotation_turns_the_pixels_exactly(self) -> None:
        np.testing.assert_array_equal(straight_image(_frame(IMAGE, rotation=180)), [[6, 5, 4], [3, 2, 1]])
        np.testing.assert_array_equal(straight_image(_frame(IMAGE, rotation=90)), np.rot90(IMAGE, 3))
        np.testing.assert_array_equal(straight_image(_frame(IMAGE, rotation=270)), np.rot90(IMAGE, 1))

    def test_rotation_90_and_the_mirror_are_a_transpose(self) -> None:
        np.testing.assert_array_equal(straight_image(_frame(IMAGE, rotation=90, mirror=True)), IMAGE.T)

    def test_rotation_180_and_the_mirror_are_a_flip_top_to_bottom(self) -> None:
        np.testing.assert_array_equal(straight_image(_frame(IMAGE, rotation=180, mirror=True)), IMAGE[::-1])

    def test_a_color_image_keeps_its_channels(self) -> None:
        bgr = np.stack([IMAGE, IMAGE * 10, IMAGE * 20], axis=-1)
        straight = straight_image(_frame(bgr, rotation=90, mirror=True))
        self.assertEqual(straight.shape, (3, 2, 3))
        np.testing.assert_array_equal(straight[0, 1], [4, 40, 80])
        self.assertTrue(straight.flags['C_CONTIGUOUS'])

    def test_another_map_is_drawn_through_it(self) -> None:
        image = np.zeros((48, 64), np.uint8)
        image[:, 10] = 255
        lens = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
        view = lens.copy()
        view[0, 2] += 16.0
        frame = CameraFrame(0, FrameType.VIDEO, image, 0.0, reprojection=PerspectiveReprojection(FlatLens(lens), (64, 48), view, source_size=(64, 48)),
                            straightened=False)
        straight = straight_image(frame)
        self.assertEqual(int(np.argmax(straight[24])), 26)       # a 16 px shift right


class StraightCornersTest(unittest.TestCase):
    def test_each_corner_samples_the_pixel_straight_image_shows_there(self) -> None:
        """A corner's source, read from the frame's image, is the straight image's pixel at that corner."""
        for rotation in (0, 90, 180, 270):
            for mirror in (False, True):
                frame = _frame(IMAGE, rotation=rotation, mirror=mirror)
                straight = straight_image(frame)
                quad = straight_corners(frame)
                h, w = IMAGE.shape
                for corner, (row, column) in ((quad.top_left, (0, 0)), (quad.top_right, (0, -1)),
                                              (quad.bottom_right, (-1, -1)), (quad.bottom_left, (-1, 0))):
                    source = IMAGE[min(int(corner.y * h), h - 1), min(int(corner.x * w), w - 1)]
                    self.assertEqual(source, straight[row, column], (rotation, mirror))


class SourceSizeTest(unittest.TestCase):
    """A straight image of another size than its source through the rotation, as the OAK-D's warp at PC makes: the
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
        frame = CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 0.0, reprojection=doubled, straightened=False)
        self.assertEqual(straight_image(frame).shape, (96, 128, 3))
        corners = straight_corners(frame)
        for point, (x, y) in zip((corners.top_left, corners.top_right, corners.bottom_right, corners.bottom_left), ((0, 0), (1, 0), (1, 1), (0, 1))):
            self.assertAlmostEqual(point.x, x, places=6)
            self.assertAlmostEqual(point.y, y, places=6)


if __name__ == '__main__':
    unittest.main()
