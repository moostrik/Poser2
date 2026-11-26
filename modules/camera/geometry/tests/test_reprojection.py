"""The reprojection: its map against today's warp and tilt homography, the mount, the roll, the bearing of a column,
the depth scale and points both ways. The forward model of a camera (a point in space through a turned lens) is
written here in its plain form, so the module cannot pass by agreeing with itself."""

import math
import unittest

import numpy as np

from modules.camera.geometry import WARP_MESH, frame_window, source_lens, warp_mesh_points, \
    CylindricalReprojection, EquidistantLens, FlatLens, PerspectiveReprojection
from modules.camera.geometry.tilt_correction import FLIP_V, tilt_homography

MONO: tuple[int, int] = (1280, 800)
MONO_FOV_H: float = 127.0
LENS_FOV: float = 128.9
LENS_CENTER: tuple[float, float] = (-10.5, 10.5)

COLOR: tuple[int, int] = (900, 720)
FOCAL: float = 538.0
INTRINSICS: np.ndarray = np.array([[FOCAL, 0.0, 450.0], [0.0, FOCAL, 360.0], [0.0, 0.0, 1.0]])


def turned(point: np.ndarray, mount: float, tilt: float, roll: float) -> np.ndarray:
    """A level-frame point (x right, y down, z ahead) in the frame of a camera aimed `tilt` (°) up and then turned
    about its axis by `mount` + `roll` (°), gravity toward its +x."""
    t, r = math.radians(tilt), math.radians(mount + roll)
    x, y, z = point
    y, z = y * math.cos(t) + z * math.sin(t), -y * math.sin(t) + z * math.cos(t)
    return np.array([x * math.cos(r) + y * math.sin(r), -x * math.sin(r) + y * math.cos(r), z])


def flat_pixel(point: np.ndarray) -> np.ndarray:
    return np.array([FOCAL * point[0] / point[2] + 450.0, FOCAL * point[1] / point[2] + 360.0])


def equidistant_pixel(point: np.ndarray, focal: float, cx: float, cy: float) -> np.ndarray:
    angle: float = math.acos(point[2] / float(np.linalg.norm(point)))
    psi: float = math.atan2(point[1], point[0])
    return np.array([cx + focal * angle * math.cos(psi), cy + focal * angle * math.sin(psi)])


def mono_cylindrical(tilt: float, mount: float = 0.0, roll: float = 0.0) -> CylindricalReprojection:
    lens = EquidistantLens(*source_lens(MONO, MONO[0], MONO_FOV_H, LENS_FOV, LENS_CENTER))
    window = frame_window(MONO, MONO, MONO[0], MONO_FOV_H, tilt, LENS_FOV, LENS_CENTER)
    return CylindricalReprojection(lens, MONO, window, mount, tilt, roll)


def grid(size: tuple[int, int], n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.linspace(0.0, size[0] - 1.0, n), np.linspace(0.0, size[1] - 1.0, n)


class TodaysWarpTest(unittest.TestCase):
    def test_cylindrical_from_an_equidistant_lens_is_the_warp_mesh(self) -> None:
        for tilt in (0.0, 16.0, -10.0):
            with self.subTest(tilt=tilt):
                expected = np.array(warp_mesh_points(MONO, MONO, MONO[0], MONO_FOV_H, tilt,
                                                     lens_fov=LENS_FOV, lens_center=LENS_CENTER))
                mapped = mono_cylindrical(tilt).map(*grid(MONO, WARP_MESH)).reshape(-1, 2)
                np.testing.assert_allclose(mapped, expected, atol=1e-6)

    def test_perspective_from_a_flat_lens_is_the_tilt_homography(self) -> None:
        for tilt in (-30.0, -5.0, 0.0, 20.0):
            with self.subTest(tilt=tilt):
                to_uv = np.diag([1.0 / COLOR[0], 1.0 / COLOR[1], 1.0])
                to_level = np.linalg.inv(to_uv) @ tilt_homography(INTRINSICS.tolist(), COLOR, tilt) @ to_uv
                reprojection = PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR, tilt=tilt)
                points = np.array([[0.0, 0.0], [900.0, 0.0], [450.0, 360.0], [120.0, 700.0], [900.0, 720.0]])
                level = (to_level @ np.column_stack([points, np.ones(len(points))]).T).T
                np.testing.assert_allclose(reprojection.straight_points(points), level[:, :2] / level[:, 2:],
                                           atol=1e-6)

    def test_perspective_through_flip_v_is_the_tilt_correction(self) -> None:
        """The frame's rows run against the lens: the correction's homography is the opposite tilt on the
        lens with its center row flipped."""
        tilt: float = -30.0
        flipped = INTRINSICS.copy()
        flipped[1, 2] = COLOR[1] - flipped[1, 2]
        to_uv = np.diag([1.0 / COLOR[0], 1.0 / COLOR[1], 1.0])
        correction = FLIP_V @ tilt_homography(INTRINSICS.tolist(), COLOR, tilt) @ FLIP_V
        reprojection = PerspectiveReprojection.fitted(FlatLens(flipped), COLOR, tilt=-tilt)
        points = np.array([[0.1, 0.2], [0.9, 0.1], [0.5, 0.5], [0.3, 0.95]])
        level = (correction @ np.column_stack([points, np.ones(len(points))]).T).T
        straight = reprojection.straight_points(points * COLOR) / COLOR
        np.testing.assert_allclose(straight, level[:, :2] / level[:, 2:], atol=1e-9)


class StraightLinesTest(unittest.TestCase):
    def test_perspective_from_an_equidistant_lens_keeps_a_straight_line_straight(self) -> None:
        focal, cx, cy = source_lens(MONO, MONO[0], MONO_FOV_H, LENS_FOV, LENS_CENTER)
        lens = EquidistantLens(focal, cx, cy)
        view = np.array([[400.0, 0.0, 640.0], [0.0, 400.0, 400.0], [0.0, 0.0, 1.0]])
        reprojection = PerspectiveReprojection(lens, MONO, view, tilt=12.0)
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
        reprojection = CylindricalReprojection(FlatLens(INTRINSICS), COLOR, window, tilt=10.0)
        for bearing in (-25.0, 0.0, 15.0, 30.0):
            with self.subTest(bearing=bearing):
                b = math.radians(bearing)
                columns = [float(reprojection.straight_points(
                    flat_pixel(turned(np.array([math.sin(b) * 3.0, -h, math.cos(b) * 3.0]), 0.0, 10.0, 0.0))[None])[0, 0])
                    for h in (-0.8, 0.0, 0.6, 1.2)]
                np.testing.assert_allclose(columns, (COLOR[0] - 1) / 2.0 + b * window.focal, atol=1e-6)


class MountTest(unittest.TestCase):
    def test_mount_180_is_both_flips(self) -> None:
        reprojection = PerspectiveReprojection(FlatLens(INTRINSICS), COLOR, INTRINSICS)
        upside_down = PerspectiveReprojection(FlatLens(INTRINSICS), COLOR, INTRINSICS, mount=180.0)
        xs, ys = np.linspace(0.0, 900.0, 7), np.linspace(0.0, 720.0, 5)
        upright = reprojection.map(xs, ys)
        np.testing.assert_allclose(upside_down.map(xs, ys), upright[::-1, ::-1], atol=1e-9)
        np.testing.assert_allclose(upside_down.map(xs, ys), np.array([900.0, 720.0]) - upright, atol=1e-9)

    def test_mount_90_is_a_quarter_turn(self) -> None:
        """A point a camera mounted on its side sees: the source pixel the map reads for it, turned a quarter
        about the lens center, is where an upright camera sees it."""
        square: np.ndarray = np.array([[FOCAL, 0.0, 360.0], [0.0, FOCAL, 360.0], [0.0, 0.0, 1.0]])
        sideways = PerspectiveReprojection(FlatLens(square), (720, 720), square, mount=90.0)
        upright = PerspectiveReprojection(FlatLens(square), (720, 720), square)
        points = np.array([[100.0, 200.0], [360.0, 360.0], [650.0, 90.0]])
        turned_source = sideways.source_points(points) - 360.0
        quarter = np.column_stack([-turned_source[:, 1], turned_source[:, 0]]) + 360.0
        np.testing.assert_allclose(quarter, upright.source_points(points), atol=1e-9)

    def test_a_point_lands_where_the_turned_camera_sees_it(self) -> None:
        for mount in (0.0, 90.0, 180.0, 270.0):
            reprojection = PerspectiveReprojection(FlatLens(INTRINSICS), COLOR, INTRINSICS, mount=mount, tilt=8.0)
            for point in (np.array([0.4, -0.3, 3.0]), np.array([-0.9, 0.5, 2.0])):
                with self.subTest(mount=mount, point=point):
                    level = flat_pixel(point)
                    np.testing.assert_allclose(reprojection.source_points(level[None])[0],
                                               flat_pixel(turned(point, mount, 8.0, 0.0)), atol=1e-9)


class RollTest(unittest.TestCase):
    def test_a_roll_turns_the_horizon_by_its_angle(self) -> None:
        for roll in (-7.0, 3.0, 12.0):
            with self.subTest(roll=roll):
                reprojection = PerspectiveReprojection(FlatLens(INTRINSICS), COLOR, INTRINSICS, roll=roll)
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
        focal, cx, cy = source_lens(MONO, MONO[0], MONO_FOV_H, LENS_FOV, LENS_CENTER)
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
        for reprojection in (mono_cylindrical(16.0, roll=3.0), mono_cylindrical(-5.0, mount=180.0),
                             PerspectiveReprojection.fitted(FlatLens(INTRINSICS), COLOR, mount=90.0, tilt=10.0)):
            with self.subTest(reprojection=type(reprojection).__name__, mount=reprojection.mount):
                inside = points * np.array(reprojection.size) / np.array(MONO)
                np.testing.assert_allclose(reprojection.straight_points(reprojection.source_points(inside)), inside,
                                           atol=1e-6)


if __name__ == '__main__':
    unittest.main()
