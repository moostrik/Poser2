"""`TiltCorrection`: when the frames are straightened anew, a new reprojection only for a real change; boxes and
keypoints through it."""

import math
import unittest

import numpy as np

from modules.camera import Projection
from modules.camera.geometry import PerspectiveReprojection, TiltCorrection, camera_rotation, corrected_keypoints, \
    corrected_roi, rotation_reprojection, straight_intrinsics
from modules.utils import Rect

FOCAL: float = 538.0
LENS: list[list[float]] = [[FOCAL, 0.0, 450.0], [0.0, FOCAL, 360.0], [0.0, 0.0, 1.0]]
SIZE: tuple[int, int] = (900, 720)


def frame_pixel(point: tuple[float, float, float], tilt: float, roll: float = 0.0, rotation: float = 0.0) -> np.ndarray:
    """A level-frame point (x right, y down, z ahead) as a camera `tilt` (°) up and turned by `rotation` plus `roll`
    (°), as its IMU reads them, puts it in its frame, whose rows run opposite to the lens's."""
    x, y, z = camera_rotation(rotation, tilt, roll) @ np.array(point, dtype=np.float64)
    return np.array([FOCAL * x / z + 450.0, SIZE[1] - (FOCAL * y / z + 360.0)])


class TiltCorrectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.correction = TiltCorrection(True)

    def test_a_small_change_keeps_the_reprojection(self) -> None:
        self.correction.update(-30.0, 0.0, LENS, SIZE)
        first = self.correction.reprojection
        self.assertIsNotNone(first)
        self.correction.update(-30.2, 0.0, LENS, SIZE)
        self.assertIs(self.correction.reprojection, first)

    def test_a_real_change_makes_a_new_reprojection(self) -> None:
        self.correction.update(-30.0, 0.0, LENS, SIZE)
        first = self.correction.reprojection
        self.correction.update(-30.5, 0.0, LENS, SIZE)
        self.assertIsNot(self.correction.reprojection, first)

    def test_the_view_tilt_is_the_tilt_it_is_not_turned_by(self) -> None:
        # Looking at view_tilt 5 from a camera at -30 turns the frame as looking level from one at -35
        for projection in (Projection.PERSPECTIVE, Projection.CYLINDRICAL):
            with self.subTest(projection=projection):
                at_view = TiltCorrection(True, 5.0, projection=projection)
                at_view.update(-30.0, 0.0, LENS, SIZE)
                level = TiltCorrection(True, 0.0, projection=projection)
                level.update(-35.0, 0.0, LENS, SIZE)
                assert at_view.reprojection is not None and level.reprojection is not None
                self.assertEqual(at_view.tilt, -30.0)
                points = np.array([[100.0, 80.0], [450.0, 360.0], [800.0, 650.0]])
                np.testing.assert_allclose(at_view.reprojection.straight_points(points),
                                           level.reprojection.straight_points(points), atol=1e-9)

    def test_a_level_view_at_the_camera_s_tilt_is_not_turned(self) -> None:
        correction = TiltCorrection(True, -30.0)
        correction.update(-30.0, 0.0, LENS, SIZE)
        assert correction.reprojection is not None
        seen = np.array([frame_pixel((0.7, -height, 3.0), -30.0) for height in (0.0, 0.8, 1.6)])
        straight = correction.reprojection.straight_points(seen)
        self.assertGreater(float(np.ptp(straight[:, 0])), 1.0)     # the camera's own view: a vertical line converges

    def test_a_vertical_line_comes_out_vertical_in_the_frames_rows(self) -> None:
        self.correction.update(-30.0, 0.0, LENS, SIZE)
        reprojection = self.correction.reprojection
        assert reprojection is not None
        seen = np.array([frame_pixel((0.7, -height, 3.0), -30.0) for height in (0.0, 0.8, 1.6)])
        straight = reprojection.straight_points(seen)
        self.assertAlmostEqual(float(np.ptp(straight[:, 0])), 0.0, places=9)
        self.assertTrue(np.all(np.diff(straight[:, 1]) > 0.0))      # higher up is higher in the frame's rows

    def test_a_rolled_camera_s_horizontal_line_comes_out_level(self) -> None:
        for rotation in (0.0, 180.0):
            with self.subTest(rotation=rotation):
                correction = TiltCorrection(True, rotation=rotation)
                correction.update(-20.0, rotation + 6.0, LENS, SIZE)       # the IMU's roll holds the rotation
                reprojection = correction.reprojection
                assert reprojection is not None
                self.assertAlmostEqual(correction.roll, 6.0)
                seen = np.array([frame_pixel((x, 0.4, 3.0), -20.0, 6.0, rotation) for x in (-1.0, 0.0, 1.0)])
                straight = reprojection.straight_points(seen)
                self.assertAlmostEqual(float(np.ptp(straight[:, 1])), 0.0, places=6)
                self.assertGreater(float(np.ptp(seen[:, 1])), 20.0)     # tilted by the roll before

    def test_cylindrical_puts_a_bearing_on_each_column(self) -> None:
        correction = TiltCorrection(True, projection=Projection.CYLINDRICAL)
        correction.update(-20.0, 0.0, LENS, SIZE)
        reprojection = correction.reprojection
        assert reprojection is not None
        for bearing in (-30.0, 10.0, 35.0):
            with self.subTest(bearing=bearing):
                b = math.radians(bearing)
                seen = np.array([frame_pixel((2.0 * math.sin(b), -height, 2.0 * math.cos(b)), -20.0)
                                 for height in (-0.5, 0.3, 1.2)])
                columns = reprojection.straight_points(seen)[:, 0]
                np.testing.assert_allclose(columns, (SIZE[0] - 1) / 2.0 + FOCAL * b, atol=1e-6)

    def test_a_roll_change_makes_a_new_reprojection(self) -> None:
        self.correction.update(-30.0, 2.0, LENS, SIZE)
        first = self.correction.reprojection
        self.correction.update(-30.0, 2.2, LENS, SIZE)
        self.assertIs(self.correction.reprojection, first)
        self.correction.update(-30.0, 2.5, LENS, SIZE)
        self.assertIsNot(self.correction.reprojection, first)

    def test_another_lens_or_size_makes_a_new_reprojection(self) -> None:
        other: list[list[float]] = [[FOCAL + 1.0, 0.0, 450.0], [0.0, FOCAL, 360.0], [0.0, 0.0, 1.0]]
        for tilt in (-30.0, math.nan):                              # with a tilt, and by the rotation alone
            with self.subTest(tilt=tilt):
                correction = TiltCorrection(True, rotation=90)
                correction.update(tilt, 90.0, LENS, SIZE)
                first = correction.reprojection
                assert isinstance(first, PerspectiveReprojection)
                correction.update(tilt, 90.0, [list(row) for row in LENS], SIZE)
                self.assertIs(correction.reprojection, first)
                correction.update(tilt, 90.0, other, SIZE)
                second = correction.reprojection
                assert isinstance(second, PerspectiveReprojection)
                self.assertNotAlmostEqual(float(second.intrinsics[1, 1]), float(first.intrinsics[1, 1]))
                correction.update(tilt, 90.0, other, (640, 480))
                self.assertIsNot(correction.reprojection, second)

    def test_a_rotation_is_the_camera_s_lens_s_and_without_one_its_pixels(self) -> None:
        correction = TiltCorrection(True, rotation=90)
        correction.update(math.nan, math.nan, None, SIZE)
        assert correction.reprojection is not None
        self.assertFalse(correction.reprojection.has_lens)
        correction.update(math.nan, math.nan, LENS, SIZE)
        assert correction.reprojection is not None
        self.assertTrue(correction.reprojection.has_lens)

    def test_no_reading_no_lens_or_no_correction_is_no_reprojection(self) -> None:
        self.correction.update(math.nan, 0.0, LENS, SIZE)
        self.assertIsNone(self.correction.reprojection)
        self.correction.update(-30.0, 0.0, None, SIZE)
        self.assertIsNone(self.correction.reprojection)
        off = TiltCorrection(False)
        off.update(-30.0, 0.0, LENS, SIZE)
        self.assertIsNone(off.reprojection)


class StraightIntrinsicsTest(unittest.TestCase):
    OFF_CENTER: list[list[float]] = [[FOCAL, 0.0, 441.0], [0.0, FOCAL, 372.0], [0.0, 0.0, 1.0]]

    def test_a_straight_frame_s_lens_is_its_view_s_and_a_mirror_turns_its_center(self) -> None:
        correction = TiltCorrection(True, rotation=90)
        correction.update(-20.0, 90.0, self.OFF_CENTER, SIZE)
        reprojection = correction.reprojection
        assert isinstance(reprojection, PerspectiveReprojection)
        plain = straight_intrinsics(self.OFF_CENTER, reprojection, False, SIZE)
        mirrored = straight_intrinsics(self.OFF_CENTER, reprojection, True, SIZE)
        assert plain is not None and mirrored is not None
        view = reprojection.intrinsics
        np.testing.assert_allclose((plain[0][0], plain[1][1], plain[0][2], plain[1][2]),
                                   (view[0, 0], view[1, 1], view[0, 2], SIZE[0] - view[1, 2]))     # its rows as the lens's
        self.assertAlmostEqual(mirrored[0][2], SIZE[1] - plain[0][2])

    def test_a_frame_not_straightened_keeps_its_lens_and_one_without_has_none(self) -> None:
        self.assertEqual(straight_intrinsics(self.OFF_CENTER, None, False, SIZE), self.OFF_CENTER)
        mirrored = straight_intrinsics(self.OFF_CENTER, None, True, SIZE)
        assert mirrored is not None
        self.assertEqual(mirrored[0][2], SIZE[0] - 441.0)
        self.assertIsNone(straight_intrinsics(None, None, False, SIZE))
        self.assertIsNone(straight_intrinsics(self.OFF_CENTER, rotation_reprojection(SIZE, 90.0), False, SIZE))


class CorrectedPointsTest(unittest.TestCase):
    def setUp(self) -> None:
        correction = TiltCorrection(True)
        correction.update(-30.0, 0.0, LENS, SIZE)
        assert correction.reprojection is not None
        self.reprojection = correction.reprojection

    def test_keypoints_move_with_the_frame_and_keep_their_scores(self) -> None:
        keypoints = np.array([[0.5, 0.5, 0.9], [0.2, 0.8, 0.4]], dtype=np.float32)
        moved = corrected_keypoints(keypoints, self.reprojection)
        assert moved is not None
        expected = self.reprojection.straight_points(keypoints[:, :2].astype(np.float64) * SIZE) / SIZE
        np.testing.assert_allclose(moved[:, :2], expected, atol=1e-6)
        np.testing.assert_array_equal(moved[:, 2], keypoints[:, 2])

    def test_a_box_holds_its_moved_edges(self) -> None:
        roi = Rect(0.3, 0.2, 0.4, 0.5)
        box = corrected_roi(roi, self.reprojection)
        along = np.linspace(0.0, 1.0, 41)
        edge = np.column_stack([0.3 + 0.4 * along, np.full(41, 0.2)])
        moved = self.reprojection.straight_points(edge * SIZE) / SIZE
        self.assertLessEqual(box.x, float(moved[:, 0].min()) + 1e-9)
        self.assertGreaterEqual(box.x + box.width, float(moved[:, 0].max()) - 1e-9)
        self.assertLessEqual(box.y, float(moved[:, 1].min()) + 1e-3)


if __name__ == '__main__':
    unittest.main()
