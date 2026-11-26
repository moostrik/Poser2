"""`TiltCorrection`: when the frames are straightened anew, a new reprojection only for a real change; boxes and
keypoints through it."""

import math
import unittest

import numpy as np

from modules.camera import Projection
from modules.camera.geometry import TiltCorrection, TiltCorrectionSettings, camera_rotation, corrected_keypoints, \
    corrected_roi
from modules.utils import Rect

FOCAL: float = 538.0
LENS: list[list[float]] = [[FOCAL, 0.0, 450.0], [0.0, FOCAL, 360.0], [0.0, 0.0, 1.0]]
SIZE: tuple[int, int] = (900, 720)


def frame_pixel(point: tuple[float, float, float], tilt: float, roll: float = 0.0, mount: float = 0.0) -> np.ndarray:
    """A level-frame point (x right, y down, z ahead) as a camera `tilt` (°) up and turned by `mount` plus `roll`
    (°), as its IMU reads them, puts it in its frame, whose rows run opposite to the lens's."""
    x, y, z = camera_rotation(mount, tilt, roll) @ np.array(point, dtype=np.float64)
    return np.array([FOCAL * x / z + 450.0, SIZE[1] - (FOCAL * y / z + 360.0)])


class TiltCorrectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = TiltCorrectionSettings()
        self.settings.enabled = True
        self.correction = TiltCorrection(self.settings)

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

    def test_the_offset_adds_to_the_tilt(self) -> None:
        self.correction.update(-30.0, 0.0, LENS, SIZE)
        first = self.correction.reprojection
        self.settings.offset = 5.0
        self.correction.update(-30.0, 0.0, LENS, SIZE)
        self.assertIsNot(self.correction.reprojection, first)

    def test_a_vertical_line_comes_out_vertical_in_the_frames_rows(self) -> None:
        self.correction.update(-30.0, 0.0, LENS, SIZE)
        reprojection = self.correction.reprojection
        assert reprojection is not None
        seen = np.array([frame_pixel((0.7, -height, 3.0), -30.0) for height in (0.0, 0.8, 1.6)])
        straight = reprojection.straight_points(seen)
        self.assertAlmostEqual(float(np.ptp(straight[:, 0])), 0.0, places=9)
        self.assertTrue(np.all(np.diff(straight[:, 1]) > 0.0))      # higher up is higher in the frame's rows

    def test_a_rolled_camera_s_horizontal_line_comes_out_level(self) -> None:
        for mount in (0.0, 180.0):
            with self.subTest(mount=mount):
                correction = TiltCorrection(self.settings, mount)
                correction.update(-20.0, mount + 6.0, LENS, SIZE)       # the IMU's roll holds the mount
                reprojection = correction.reprojection
                assert reprojection is not None
                self.assertAlmostEqual(correction.roll, 6.0)
                seen = np.array([frame_pixel((x, 0.4, 3.0), -20.0, 6.0, mount) for x in (-1.0, 0.0, 1.0)])
                straight = reprojection.straight_points(seen)
                self.assertAlmostEqual(float(np.ptp(straight[:, 1])), 0.0, places=6)
                self.assertGreater(float(np.ptp(seen[:, 1])), 20.0)     # tilted by the roll before

    def test_cylindrical_puts_a_bearing_on_each_column(self) -> None:
        correction = TiltCorrection(self.settings, projection=Projection.CYLINDRICAL)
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

    def test_no_reading_no_lens_or_no_correction_is_no_reprojection(self) -> None:
        self.correction.update(math.nan, 0.0, LENS, SIZE)
        self.assertIsNone(self.correction.reprojection)
        self.correction.update(-30.0, 0.0, None, SIZE)
        self.assertIsNone(self.correction.reprojection)
        self.correction.update(-30.0, 0.0, LENS, SIZE)
        self.settings.enabled = False
        self.correction.update(-30.0, 0.0, LENS, SIZE)
        self.assertIsNone(self.correction.reprojection)


class CorrectedPointsTest(unittest.TestCase):
    def setUp(self) -> None:
        settings = TiltCorrectionSettings()
        settings.enabled = True
        correction = TiltCorrection(settings)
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
