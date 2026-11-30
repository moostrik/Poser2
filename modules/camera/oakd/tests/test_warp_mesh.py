"""`build_warp_mesh` hands each OAK-D its warp's dense mesh, as depthai points, in its projection. On a depthai 2
install (`.venv-oakd`)."""

import unittest
from dataclasses import replace

import numpy as np

from modules.camera import Projection
from modules.camera.geometry import WARP_MESH, MountConfig
from modules.camera.geometry import frame_window
from modules.camera.oakd.warp_mesh import build_warp_mesh, clip_warp_mesh, frame_to_sensor


def as_tuples(points) -> np.ndarray:
    return np.array([(p.x, p.y) for p in points], dtype=np.float32)


class BuildWarpMeshTest(unittest.TestCase):
    """`build_warp_mesh` hands each camera its warp's dense mesh."""

    def _mount(self, tilt: float, mirror: bool = True, rotation: int = 0,
               projection: Projection = Projection.CYLINDRICAL) -> MountConfig:
        return MountConfig(rotation=rotation, mirror=mirror, view_tilt=tilt, tilt=tilt, fov=127.0, projection=projection)

    def test_a_tilt_gives_the_dense_mesh(self) -> None:
        mesh, mw, mh = build_warp_mesh((1280, 800), (1280, 800), 1280, self._mount(15.0))
        self.assertEqual((mw, mh), (WARP_MESH, WARP_MESH))
        self.assertEqual(len(mesh), WARP_MESH * WARP_MESH)

    def test_the_perspective_square_is_hd_trio_s_dense_mesh(self) -> None:
        mount = replace(self._mount(0.0, projection=Projection.PERSPECTIVE), lens=(567.0, 634.5, 362.3))
        mesh, mw, mh = build_warp_mesh((1280, 720), (720, 720), 1280, mount)
        self.assertEqual((mw, mh), (WARP_MESH, WARP_MESH))
        pts = as_tuples(mesh).reshape(mh, mw, 2)
        self.assertTrue(np.all((pts[..., 0] > 0.0) & (pts[..., 0] < 1279.0)))     # the square reads the sensor

    def test_no_tilt_is_the_reprojection_not_identity(self) -> None:
        # Tilt 0 still reprojects the equidistant frame to the cylindrical contract. The mesh is mirror-symmetric
        # about the center column (an even grid has no point ON it, so the two middle columns average to it); the
        # corners are not the identity, because a fisheye's corners bow.
        mesh, mw, mh = build_warp_mesh((1280, 800), (1280, 800), 1280, self._mount(0.0, mirror=False))
        pts = as_tuples(mesh).reshape(mh, mw, 2)
        cx = 1279.0 / 2.0
        w = mw // 2
        np.testing.assert_allclose(pts[:, w - 1:w + 1, 0].mean(axis=1), cx, atol=1e-2)
        np.testing.assert_allclose(pts[:, :, 0], 2.0 * cx - pts[:, ::-1, 0], atol=1e-2)
        top_left = pts[0, 0]
        self.assertGreater(float(np.hypot(top_left[0] - 0.0, top_left[1] - 0.0)), 1.0)


class RotationTest(unittest.TestCase):
    """One rule for the live and the clip warp: a raw clip is the sensor through the rotation and the mirror it was shot
    with."""

    SRC: tuple[int, int] = (1280, 800)

    def sample(self, mesh: np.ndarray, x: float, y: float) -> np.ndarray:
        """The mesh read bilinearly at output pixel (x, y), as the Warp node reads it."""
        grid = mesh.reshape(WARP_MESH, WARP_MESH, 2)
        u, v = x / (self.SRC[0] - 1) * (WARP_MESH - 1), y / (self.SRC[1] - 1) * (WARP_MESH - 1)
        i, j = min(int(u), WARP_MESH - 2), min(int(v), WARP_MESH - 2)
        fu, fv = u - i, v - j
        top = grid[j, i] * (1 - fu) + grid[j, i + 1] * fu
        bottom = grid[j + 1, i] * (1 - fu) + grid[j + 1, i + 1] * fu
        return top * (1 - fv) + bottom * fv

    def test_a_live_and_a_clip_warp_at_rotation_180_with_a_tilt_land_on_the_same_pixels(self) -> None:
        """A point in front of a camera hung upside down and tilted: the live warp reads the sensor pixel the lens put
        it on, and the clip's warp the same pixel of the clip, the sensor turned and mirrored, at the same output."""
        lens = (565.0, 634.5, 410.3)                # a unit's own lens, off the sensor's center
        mount = MountConfig(rotation=180, mirror=True, fov=127.0, view_tilt=12.0, tilt=12.0, lens=lens)
        live = as_tuples(build_warp_mesh(self.SRC, self.SRC, self.SRC[0], mount)[0])
        clip = as_tuples(clip_warp_mesh(self.SRC, self.SRC, self.SRC[0], mount)[0])
        focal, cx, cy = lens
        window = frame_window(self.SRC, self.SRC, self.SRC[0], 127.0, 12.0)
        for bearing, elevation in ((0.0, 0.0), (20.0, -15.0), (-35.0, 10.0)):
            with self.subTest(bearing=bearing, elevation=elevation):
                b, e = np.radians(bearing), np.radians(elevation)
                ray = np.array([np.cos(e) * np.sin(b), -np.sin(e), np.cos(e) * np.cos(b)])
                t = np.radians(12.0)
                ray = np.array([ray[0], np.cos(t) * ray[1] + np.sin(t) * ray[2], -np.sin(t) * ray[1] + np.cos(t) * ray[2]])
                ray = np.array([-ray[0], -ray[1], ray[2]])          # the camera upside down
                angle, psi = np.arccos(ray[2]), np.arctan2(ray[1], ray[0])
                sensor = np.array([cx + focal * angle * np.cos(psi), cy + focal * angle * np.sin(psi)])
                column = (self.SRC[0] - 1) / 2.0 + np.radians(bearing) * window.focal
                output = ((self.SRC[0] - 1) - column, window.row(elevation))    # mirrored last
                np.testing.assert_allclose(self.sample(live, *output), sensor, atol=0.3)
                clip_pixel = np.array([sensor[0], (self.SRC[1] - 1) - sensor[1]])   # turned 180, then mirrored
                np.testing.assert_allclose(self.sample(clip, *output), clip_pixel, atol=0.3)


class FrameToSensorTest(unittest.TestCase):
    """`frame_to_sensor` maps the delivered frame onto the sensor, for the exposure region."""

    def test_the_center_column_is_the_sensors_and_the_mirror_swaps_the_sides(self) -> None:
        straight = MountConfig(rotation=0, mirror=False, view_tilt=0.0, tilt=0.0, fov=127.0)
        mirrored = MountConfig(rotation=0, mirror=True, view_tilt=0.0, tilt=0.0, fov=127.0)
        to_sensor = frame_to_sensor((1280, 800), (1280, 800), 1280, straight)
        self.assertAlmostEqual(to_sensor(0.5, 0.5)[0], 639.5, delta=1.0)
        left = to_sensor(0.1, 0.5)
        right = frame_to_sensor((1280, 800), (1280, 800), 1280, mirrored)(0.9, 0.5)
        self.assertAlmostEqual(left[0], right[0], places=3)
        self.assertAlmostEqual(left[1], right[1], places=3)


if __name__ == "__main__":
    unittest.main()
