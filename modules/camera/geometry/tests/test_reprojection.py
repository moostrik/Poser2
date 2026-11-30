"""The reprojection: the fitted level picture, straight lines, the rotation, the roll, the bearing of a column, the depth
scale and points both ways. The forward model of a camera (a point in space through a turned lens) is
written here in its plain form, so the module cannot pass by agreeing with itself."""

import math
import unittest

import numpy as np

from modules.camera.geometry import frame_window, source_lens, CylindricalReprojection, EquidistantLens, FlatLens, PerspectiveReprojection, \
    rotation_reprojection, straight_field

MONO: tuple[int, int] = (1280, 800)
MONO_FOV_H: float = 127.0
LENS: tuple[float, float, float] = (565.0, 634.5, 410.3)   # one White Space unit's factory lens: focal px/rad, cx, cy

COLOR: tuple[int, int] = (900, 720)
FOCAL: float = 538.0
INTRINSICS: np.ndarray = np.array([[FOCAL, 0.0, 450.0], [0.0, FOCAL, 360.0], [0.0, 0.0, 1.0]])


def turned(point: np.ndarray, rotation: float, tilt: float, roll: float) -> np.ndarray:
    """A level-frame point (x right, y down, z ahead) in the frame of a camera aimed `tilt` (°) up and then turned
    about its axis by `rotation` + `roll` (°), gravity toward its +x."""
    t, r = math.radians(tilt), math.radians(rotation + roll)
    x, y, z = point
    y, z = y * math.cos(t) + z * math.sin(t), -y * math.sin(t) + z * math.cos(t)
    return np.array([x * math.cos(r) + y * math.sin(r), -x * math.sin(r) + y * math.cos(r), z])


def flat_pixel(point: np.ndarray) -> np.ndarray:
    return np.array([FOCAL * point[0] / point[2] + 450.0, FOCAL * point[1] / point[2] + 360.0])


def equidistant_pixel(point: np.ndarray, focal: float, cx: float, cy: float) -> np.ndarray:
    angle: float = math.acos(point[2] / float(np.linalg.norm(point)))
    psi: float = math.atan2(point[1], point[0])
    return np.array([cx + focal * angle * math.cos(psi), cy + focal * angle * math.sin(psi)])


def mono_cylindrical(tilt: float, rotation: float = 0.0, roll: float = 0.0) -> CylindricalReprojection:
    lens = EquidistantLens(*source_lens(MONO, MONO[0], MONO_FOV_H, LENS))
    window = frame_window(MONO, MONO, MONO[0], MONO_FOV_H, tilt)
    return CylindricalReprojection(lens, MONO, window, rotation, tilt, roll, source_size=MONO)


class FittedPerspectiveTest(unittest.TestCase):
    """A flat frame shown level at its own focal, fitted to the frame: the picture of a level camera, and the
    distance it would have measured."""

    CORNERS: np.ndarray = np.array([[0.0, 0.0], [900.0, 0.0], [900.0, 720.0], [0.0, 720.0]])

    def test_level_is_the_identity(self) -> None:
        reprojection = PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR)
        np.testing.assert_allclose(reprojection.straight_points(self.CORNERS), self.CORNERS, atol=1e-9)

    def test_the_picture_spans_every_row(self) -> None:
        for tilt in (-45.0, -30.0, -5.0, 5.0, 30.0, 45.0):
            corners = PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR, tilt=tilt).straight_points(self.CORNERS)
            self.assertAlmostEqual(float(corners[:, 1].min()), 0.0, places=6, msg=f'tilt {tilt}')
            self.assertAlmostEqual(float(corners[:, 1].max()), 720.0, places=6, msg=f'tilt {tilt}')

    def test_the_narrow_end_lies_inside_the_frame(self) -> None:
        for tilt in (-45.0, -30.0, -5.0, 5.0, 30.0, 45.0):
            reprojection = PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR, tilt=tilt)
            top = reprojection.straight_points(self.CORNERS[:2])
            bottom = reprojection.straight_points(self.CORNERS[2:])
            narrow = top if np.ptp(top[:, 0]) < np.ptp(bottom[:, 0]) else bottom
            self.assertGreaterEqual(float(narrow[:, 0].min()), -1e-9, msg=f'tilt {tilt}')
            self.assertLessEqual(float(narrow[:, 0].max()), 900.0 + 1e-9, msg=f'tilt {tilt}')

    def test_a_vertical_line_comes_out_vertical(self) -> None:
        reprojection = PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR, tilt=-30.0)
        seen = np.array([flat_pixel(turned(np.array([0.7, -height, 3.0]), 0.0, -30.0, 0.0)) for height in (0.0, 0.8, 1.6)])
        self.assertAlmostEqual(float(np.ptp(reprojection.straight_points(seen)[:, 0])), 0.0, places=9)

    def test_a_vertical_wall_reads_as_one_distance(self) -> None:
        reprojection = PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR, tilt=-30.0)
        depths: list[float] = []
        for height in (0.0, 0.8, 1.6):
            camera = turned(np.array([0.0, -height, 3.0]), 0.0, -30.0, 0.0)
            depths.append(float(reprojection.source_depth_scale(flat_pixel(camera)[None])[0] * camera[2]))
        np.testing.assert_allclose(depths, [3.0, 3.0, 3.0], atol=1e-9)


class StraightLinesTest(unittest.TestCase):
    def test_perspective_from_an_equidistant_lens_keeps_a_straight_line_straight(self) -> None:
        focal, cx, cy = source_lens(MONO, MONO[0], MONO_FOV_H, LENS)
        lens = EquidistantLens(focal, cx, cy)
        view = np.array([[400.0, 0.0, 640.0], [0.0, 400.0, 400.0], [0.0, 0.0, 1.0]])
        reprojection = PerspectiveReprojection(lens, MONO, view, tilt=12.0, source_size=MONO)
        for start, end in (((-2.0, 1.0, 3.0), (2.5, -0.5, 4.0)), ((-1.0, -1.5, 2.0), (-1.0, 1.5, 2.0))):
            with self.subTest(start=start):
                line = [np.array(start) + s * (np.array(end) - np.array(start)) for s in np.linspace(0.0, 1.0, 7)]
                seen = np.array([equidistant_pixel(turned(p, 0.0, 12.0, 0.0), focal, cx, cy) for p in line])
                straight = reprojection.straight_points(seen)
                direction = (straight[-1] - straight[0]) / np.linalg.norm(straight[-1] - straight[0])
                off_line = (straight - straight[0]) @ np.array([-direction[1], direction[0]])
                self.assertLess(float(np.abs(off_line).max()), 1e-6)

    def test_cylindrical_from_a_flat_lens_puts_a_bearing_on_each_column(self) -> None:
        window = frame_window(COLOR, COLOR, COLOR[0], 80.0, 0.0)
        reprojection = CylindricalReprojection(FlatLens(INTRINSICS), COLOR, window, tilt=10.0, source_size=COLOR)
        for bearing in (-25.0, 0.0, 15.0, 30.0):
            with self.subTest(bearing=bearing):
                b = math.radians(bearing)
                columns = [float(reprojection.straight_points(
                    flat_pixel(turned(np.array([math.sin(b) * 3.0, -h, math.cos(b) * 3.0]), 0.0, 10.0, 0.0))[None])[0, 0])
                    for h in (-0.8, 0.0, 0.6, 1.2)]
                np.testing.assert_allclose(columns, (COLOR[0] - 1) / 2.0 + b * window.focal, atol=1e-6)


class RotationTest(unittest.TestCase):
    def test_rotation_180_is_both_flips(self) -> None:
        reprojection = PerspectiveReprojection(FlatLens(INTRINSICS), COLOR, INTRINSICS, source_size=COLOR)
        upside_down = PerspectiveReprojection(FlatLens(INTRINSICS), COLOR, INTRINSICS, rotation=180.0, source_size=COLOR)
        xs, ys = np.linspace(0.0, 900.0, 7), np.linspace(0.0, 720.0, 5)
        upright = reprojection.map(xs, ys)
        np.testing.assert_allclose(upside_down.map(xs, ys), upright[::-1, ::-1], atol=1e-9)
        np.testing.assert_allclose(upside_down.map(xs, ys), np.array([900.0, 720.0]) - upright, atol=1e-9)

    def test_rotation_90_is_a_quarter_turn(self) -> None:
        """A point a camera on its side sees: the source pixel the map reads for it, turned a quarter
        about the lens center, is where an upright camera sees it."""
        square: np.ndarray = np.array([[FOCAL, 0.0, 360.0], [0.0, FOCAL, 360.0], [0.0, 0.0, 1.0]])
        sideways = PerspectiveReprojection(FlatLens(square), (720, 720), square, rotation=90.0, source_size=(720, 720))
        upright = PerspectiveReprojection(FlatLens(square), (720, 720), square, source_size=(720, 720))
        points = np.array([[100.0, 200.0], [360.0, 360.0], [650.0, 90.0]])
        turned_source = sideways.source_points(points) - 360.0
        quarter = np.column_stack([-turned_source[:, 1], turned_source[:, 0]]) + 360.0
        np.testing.assert_allclose(quarter, upright.source_points(points), atol=1e-9)

    def test_a_fitted_quarter_turn_is_exact_whatever_the_lens(self) -> None:
        """A lens of two focals and a center off the frame's, and no lens: a turn of the frame's pixels."""
        width, height = COLOR
        off = PerspectiveReprojection.fitted(FlatLens(np.array([[538.0, 0.0, 441.0], [0.0, 551.0, 372.0], [0.0, 0.0, 1.0]])),
                                             COLOR, rotation=90.0)
        pixels = rotation_reprojection(COLOR, 90.0)
        assert pixels is not None
        source = np.array([[0.0, 0.0], [width, 0.0], [width, height], [0.0, height], [123.0, 456.0]])
        turned = np.column_stack([height - source[:, 1], source[:, 0]])
        for reprojection in (off, pixels):
            with self.subTest(has_lens=reprojection.has_lens):
                self.assertEqual(reprojection.size, (height, width))
                straight = reprojection.straight_points(source)
                first = turned if abs(straight[0, 0] - turned[0, 0]) < 1.0 else np.array([height, width]) - turned
                np.testing.assert_allclose(straight, first, atol=1e-9)

    def test_a_point_lands_where_the_turned_camera_sees_it(self) -> None:
        for rotation in (0.0, 90.0, 180.0, 270.0):
            reprojection = PerspectiveReprojection(FlatLens(INTRINSICS), COLOR, INTRINSICS, rotation=rotation, tilt=8.0,
                                                   source_size=COLOR)
            for point in (np.array([0.4, -0.3, 3.0]), np.array([-0.9, 0.5, 2.0])):
                with self.subTest(rotation=rotation, point=point):
                    level = flat_pixel(point)
                    np.testing.assert_allclose(reprojection.source_points(level[None])[0],
                                               flat_pixel(turned(point, rotation, 8.0, 0.0)), atol=1e-9)


class RollTest(unittest.TestCase):
    def test_a_roll_turns_the_horizon_by_its_angle(self) -> None:
        for roll in (-7.0, 3.0, 12.0):
            with self.subTest(roll=roll):
                reprojection = PerspectiveReprojection(FlatLens(INTRINSICS), COLOR, INTRINSICS, roll=roll,
                                                       source_size=COLOR)
                horizon = reprojection.source_points(np.array([[100.0, 360.0], [800.0, 360.0]]))
                dx, dy = horizon[1] - horizon[0]
                self.assertAlmostEqual(math.degrees(math.atan2(-dy, dx)), roll, places=9)


class DepthScaleTest(unittest.TestCase):
    def test_perspective_keeps_the_z_depth_along_the_level_axis(self) -> None:
        reprojection = PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR, tilt=-25.0, roll=4.0)
        for point in (np.array([0.5, 1.2, 3.0]), np.array([-1.0, -0.4, 2.2])):
            camera = turned(point, 0.0, -25.0, 4.0)
            scale = reprojection.source_depth_scale(flat_pixel(camera)[None])[0]
            self.assertAlmostEqual(float(scale * camera[2]), float(point[2]), places=9)

    def test_cylindrical_keeps_the_radius(self) -> None:
        reprojection = mono_cylindrical(16.0)
        focal, cx, cy = source_lens(MONO, MONO[0], MONO_FOV_H, LENS)
        for point in (np.array([1.5, 0.3, 2.0]), np.array([-0.4, -1.0, 3.5])):
            camera = turned(point, 0.0, 16.0, 0.0)
            scale = reprojection.source_depth_scale(equidistant_pixel(camera, focal, cx, cy)[None])[0]
            self.assertAlmostEqual(float(scale * camera[2]), math.hypot(point[0], point[2]), places=9)

    def test_the_map_and_the_source_agree(self) -> None:
        reprojection = PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR, tilt=-25.0)
        xs, ys = np.array([10.0, 450.0, 880.0]), np.array([20.0, 700.0])
        source = reprojection.map(xs, ys).reshape(-1, 2)
        np.testing.assert_allclose(reprojection.depth_scale(xs, ys).ravel(), reprojection.source_depth_scale(source),
                                   atol=1e-9)


class PointsTest(unittest.TestCase):
    def test_points_there_and_back(self) -> None:
        points = np.array([[50.0, 40.0], [640.0, 400.0], [1200.0, 760.0]])
        for reprojection in (mono_cylindrical(16.0, roll=3.0), mono_cylindrical(-5.0, rotation=180.0),
                             PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR, rotation=90.0, tilt=10.0)):
            with self.subTest(reprojection=type(reprojection).__name__, rotation=reprojection.rotation):
                inside = points * np.array(reprojection.size) / np.array(MONO)
                np.testing.assert_allclose(reprojection.straight_points(reprojection.source_points(inside)), inside,
                                           atol=1e-6)


class HomographyTest(unittest.TestCase):
    def test_it_is_the_homogeneous_map(self) -> None:
        """At the straight image's corners and center, for every rotation, level, tilted and rolled, up to one scale."""
        lens = FlatLens(np.array([[538.0, 0.0, 441.0], [0.0, 551.0, 372.0], [0.0, 0.0, 1.0]]))
        for rotation in (0.0, 90.0, 180.0, 270.0):
            for tilt, roll in ((0.0, 0.0), (-30.0, 0.0), (25.0, 4.0)):
                with self.subTest(rotation=rotation, tilt=tilt, roll=roll):
                    reprojection = PerspectiveReprojection.fitted(lens, COLOR, rotation, tilt, roll)
                    width, height = reprojection.size
                    xs, ys = np.array([0.0, width / 2.0, width]), np.array([0.0, height / 2.0, height])
                    points = np.stack([*np.meshgrid(xs, ys), np.ones((3, 3))], axis=-1).reshape(-1, 3)
                    mapped = reprojection.map_homogeneous(xs, ys).reshape(-1, 3)
                    by_matrix = points @ reprojection.homography().T
                    np.testing.assert_allclose(by_matrix / by_matrix[:, 2:], mapped / mapped[:, 2:], atol=1e-8)
                    np.testing.assert_allclose(by_matrix, mapped * (by_matrix[0, 2] / mapped[0, 2]), atol=1e-8)


class StraightFieldTest(unittest.TestCase):
    """The field a frame's straight image spans, from its lens and its reprojection, as a centered pinhole."""

    LIST: list[list[float]] = INTRINSICS.tolist()

    def pinhole(self, focal: float, width: int) -> float:
        return math.degrees(2.0 * math.atan(width / (2.0 * focal)))

    def test_a_frame_handed_on_is_its_lens(self) -> None:
        self.assertAlmostEqual(straight_field(None, self.LIST, COLOR[0]), self.pinhole(FOCAL, COLOR[0]), places=9)

    def test_a_fitted_view_scales_the_lens(self) -> None:
        fitted = PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR, tilt=10.0)
        expected = self.pinhole(float(fitted.intrinsics[0, 0]), COLOR[0])
        self.assertAlmostEqual(straight_field(fitted, self.LIST, COLOR[0]), expected, places=9)

    def test_a_rotation_is_the_lens_s_turned(self) -> None:
        for rotation, focal in ((90.0, FOCAL + 7.0), (180.0, FOCAL), (270.0, FOCAL + 7.0)):
            with self.subTest(rotation=rotation):
                lens = FlatLens(np.array([[FOCAL, 0.0, 450.0], [0.0, FOCAL + 7.0, 360.0], [0.0, 0.0, 1.0]]))
                turned = PerspectiveReprojection.fitted(lens, COLOR, rotation=rotation)
                self.assertAlmostEqual(straight_field(turned, self.LIST, turned.size[0]),
                                       self.pinhole(focal, turned.size[0]), places=9)

    def test_a_turn_without_a_lens_has_no_field(self) -> None:
        turned = rotation_reprojection(COLOR, 90.0)
        assert turned is not None
        self.assertFalse(turned.has_lens)
        self.assertTrue(math.isnan(straight_field(turned, self.LIST, turned.size[0])))

    def test_an_equidistant_perspective_is_its_own_focal(self) -> None:
        view = PerspectiveReprojection(EquidistantLens(*LENS), (720, 720),
                                       np.array([[LENS[0], 0.0, 359.5], [0.0, LENS[0], 359.5], [0.0, 0.0, 1.0]]),
                                       source_size=MONO)
        self.assertAlmostEqual(straight_field(view, None, 720), self.pinhole(LENS[0], 720), places=9)

    def test_without_a_lens_there_is_no_field(self) -> None:
        self.assertTrue(math.isnan(straight_field(None, None, COLOR[0])))


if __name__ == '__main__':
    unittest.main()
