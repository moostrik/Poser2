"""The orbit camera frames the box's center, frames the box at zoom 1 from the diagonal view and keeps that
distance as it turns, turns with the drag, keeps its pitch and zoom in their limits, and knows which side of the box
it is on."""

import math
import unittest

import numpy as np

from modules.flow import Orbit, axis_labels, box_size, diagonal


def clip(orbit: Orbit, point: tuple[float, float, float], box: tuple[float, float, float], aspect: float = 9 / 16) -> np.ndarray:
    matrix = orbit.view_projection(box, aspect)
    p = matrix @ np.array([*point, 1.0])
    return p[:3] / p[3]


def corners(box: tuple[float, float, float]) -> list[tuple[float, float, float]]:
    return [(sx * box[0] / 2, sy * box[1] / 2, sz * box[2] / 2) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]


def diagonal_orbit(box: tuple[float, float, float], zoom: float = 1.0) -> Orbit:
    """The orbit that looks from the box's diagonal view."""
    x, y, z = diagonal(box)
    return Orbit(math.degrees(math.atan2(x, z)), math.degrees(math.asin(y)), zoom)


class OrbitTest(unittest.TestCase):
    BOX = box_size(448, 800, 0.14)

    def test_the_center_is_in_the_middle_from_any_angle(self) -> None:
        orbit = Orbit()
        for dx, dy in ((0.0, 0.0), (0.3, 0.1), (-0.7, -0.4)):
            orbit.turn(dx, dy)
            np.testing.assert_allclose(clip(orbit, (0.0, 0.0, 0.0), self.BOX)[:2], (0.0, 0.0), atol=1e-9)

    def test_zoom_1_frames_the_box_from_the_diagonal_view(self) -> None:
        for box in (box_size(288, 512, 1.0), box_size(448, 800, 0.14), box_size(64, 48, 0.5), (1.0, 1.0, 1.0)):
            for aspect in (9 / 16, 1.0, 16 / 9):
                with self.subTest(box=box, aspect=aspect):
                    reach = max(max(abs(clip(diagonal_orbit(box), corner, box, aspect)[:2])) for corner in corners(box))
                    self.assertAlmostEqual(reach, 1.0, places=9)        # every corner inside, one on the view's edge

    def test_a_cube_s_diagonal_view_looks_through_a_corner(self) -> None:
        orbit = diagonal_orbit((1.0, 1.0, 1.0))
        self.assertAlmostEqual(orbit.yaw, 45.0)
        self.assertAlmostEqual(orbit.pitch, math.degrees(math.atan(1 / math.sqrt(2))))

    def test_the_distance_stays_as_it_turns_and_zoom_magnifies(self) -> None:
        distance = float(np.linalg.norm(Orbit().eye(self.BOX, 9 / 16)))
        for yaw, pitch in ((30.0, 10.0), (-120.0, -60.0), (180.0, 85.0)):
            self.assertAlmostEqual(float(np.linalg.norm(Orbit(yaw, pitch).eye(self.BOX, 9 / 16))), distance)
        self.assertAlmostEqual(float(np.linalg.norm(Orbit(zoom=2.0).eye(self.BOX, 9 / 16))), distance / 2)

    def test_a_drag_up_comes_closer(self) -> None:
        orbit = Orbit()
        orbit.dolly(-0.1)
        self.assertGreater(orbit.zoom, 1.0)

    def test_a_drag_right_turns_the_box_right(self) -> None:
        orbit = Orbit()
        orbit.turn(0.1, 0.0)
        front = clip(orbit, (0.0, 0.0, self.BOX[2] / 2), self.BOX)     # the front face's center
        self.assertGreater(front[0], 0.0)

    def test_pitch_and_zoom_stay_in_their_limits(self) -> None:
        orbit = Orbit()
        orbit.turn(0.0, 5.0)
        self.assertLess(orbit.pitch, 90.0)
        top: float = orbit.pitch
        orbit.turn(0.0, 5.0)
        self.assertEqual(orbit.pitch, top)                              # held at its limit
        orbit.dolly(-10.0)
        closest: float = orbit.zoom
        orbit.dolly(-10.0)
        self.assertEqual(orbit.zoom, closest)
        self.assertGreater(closest, 0.0)

    def test_it_knows_the_side_it_is_on(self) -> None:
        orbit = Orbit()
        self.assertTrue(orbit.front_on_near_side())
        orbit.turn(-1.0, 0.0)                                           # 180° round
        self.assertFalse(orbit.front_on_near_side())
        self.assertTrue(math.isclose(abs(orbit.yaw), 180.0))


class AxisLabelsTest(unittest.TestCase):
    def test_from_the_front_x_goes_right_y_up_and_z_into_the_box(self) -> None:
        box = box_size(448, 800, 1.0)
        width, height = 540, 960
        labels = {name: (x, y) for name, x, y in axis_labels(Orbit().view_projection(box, width / height), box, width, height)}
        self.assertEqual(set(labels), {'x', 'y', 'z'})
        (xx, xy), (yx, yy), (zx, zy) = labels['x'], labels['y'], labels['z']
        self.assertGreater(xx, width / 2)           # x ends right of the middle, at the bottom
        self.assertGreater(xy, height / 2)
        self.assertLess(yy, height / 2)             # y ends above the middle, at the left
        self.assertLess(yx, width / 2)
        self.assertTrue(yx < zx < xx and yy < zy < xy)  # z runs back, toward the middle


if __name__ == '__main__':
    unittest.main()
