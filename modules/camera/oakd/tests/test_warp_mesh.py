"""`build_warp_mesh` hands each OAK-D the one correction it uses, as depthai points: the keystone alone gives the
pre-step-3 builders' mesh (`geometry/tests/test_keystone.py`), a tilt the dense warp mesh. On a depthai 2 install
(`.venv-oakd`)."""

import unittest

import numpy as np

from modules.camera.geometry import WARP_MESH, MountConfig
from modules.camera.geometry.tests.test_keystone import reference_square, reference_wide, as_float32, assert_same
from modules.camera.geometry import frame_window, source_lens
from modules.camera.oakd.warp_mesh import build_warp_mesh, check_keystone, clip_warp_mesh


def as_tuples(points) -> np.ndarray:
    return np.array([(p.x, p.y) for p in points], dtype=np.float32)


class BuildWarpMeshSelectsTest(unittest.TestCase):
    """`build_warp_mesh` hands each camera the one correction it uses."""

    def _mount(self, tilt: float, keystone: float, mirror: bool = True, mount: int = 0) -> MountConfig:
        return MountConfig(mount=mount, mirror=mirror, view_tilt=tilt, tilt=tilt, keystone=keystone, fov_h=127.0)

    def test_keystone_alone_uses_the_old_builder_square(self) -> None:
        # deep_flow: 1280x720 mode, square 720 output, keystone -0.22, mirror.
        mesh, mw, mh = build_warp_mesh((1280, 720), (720, 720), 1280, self._mount(0.0, -0.22))
        self.assertEqual((mw, mh), (2, 64))
        want = reference_square(1280, 720, 720, 720 * 0.5 * -0.22, True, False, 2, 64)
        assert_same(self, as_tuples(mesh), as_float32(want))

    def test_keystone_alone_uses_the_old_builder_wide(self) -> None:
        mesh, mw, mh = build_warp_mesh((1280, 800), (1280, 800), 1280, self._mount(0.0, -0.22))
        self.assertEqual((mw, mh), (2, 64))
        want = reference_wide(1280, 800, 1280 * 0.5 * -0.22, True, False, 2, 64)
        assert_same(self, as_tuples(mesh), as_float32(want))

    def test_tilt_alone_uses_the_dense_tilt_mesh(self) -> None:
        mesh, mw, mh = build_warp_mesh((1280, 800), (1280, 800), 1280, self._mount(15.0, 0.0))
        self.assertEqual((mw, mh), (WARP_MESH, WARP_MESH))
        self.assertEqual(len(mesh), WARP_MESH * WARP_MESH)

    def test_both_zero_is_the_reprojection_not_identity(self) -> None:
        # No keystone and no tilt still goes through the tilt path, which reprojects the
        # equidistant frame to the cylindrical contract. The mesh is mirror-symmetric about the
        # center column (an even grid has no point ON it, so the two middle columns average to
        # it); the corners are not the identity, because a fisheye's corners bow.
        mesh, mw, mh = build_warp_mesh((1280, 800), (1280, 800), 1280, self._mount(0.0, 0.0, mirror=False))
        pts = as_tuples(mesh).reshape(mh, mw, 2)
        cx = 1279.0 / 2.0
        w = mw // 2
        np.testing.assert_allclose(pts[:, w - 1:w + 1, 0].mean(axis=1), cx, atol=1e-2)
        np.testing.assert_allclose(pts[:, :, 0], 2.0 * cx - pts[:, ::-1, 0], atol=1e-2)
        top_left = pts[0, 0]
        self.assertGreater(float(np.hypot(top_left[0] - 0.0, top_left[1] - 0.0)), 1.0)

    def test_both_set_warns_and_takes_the_view_tilt(self) -> None:
        with self.assertLogs("modules.camera.oakd.warp_mesh", level="WARNING") as log:
            mesh, mw, mh = build_warp_mesh((1280, 800), (1280, 800), 1280, self._mount(10.0, -0.22))
        self.assertEqual((mw, mh), (WARP_MESH, WARP_MESH))
        self.assertTrue(any("exclusive" in line for line in log.output))


class MountTest(unittest.TestCase):
    """One rule for the live and the clip warp: a raw clip is the sensor through the mount and the mirror it was shot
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

    def test_a_live_and_a_clip_warp_at_mount_180_with_a_tilt_land_on_the_same_pixels(self) -> None:
        """A point in front of a camera hung upside down and tilted: the live warp reads the sensor pixel the lens put
        it on, and the clip's warp the same pixel of the clip, the sensor turned and mirrored, at the same output."""
        mount = MountConfig(mount=180, mirror=True, fov_h=127.0, view_tilt=12.0, tilt=12.0, lens_fov=128.9,
                            lens_center_x=-10.5, lens_center_y=10.5)
        live = as_tuples(build_warp_mesh(self.SRC, self.SRC, self.SRC[0], mount)[0])
        clip = as_tuples(clip_warp_mesh(self.SRC, self.SRC, self.SRC[0], mount)[0])
        focal, cx, cy = source_lens(self.SRC, self.SRC[0], 127.0, 128.9, (-10.5, 10.5))
        window = frame_window(self.SRC, self.SRC, self.SRC[0], 127.0, 12.0, 128.9, (10.5, -10.5))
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

    def test_a_keystone_at_a_quarter_turn_refuses(self) -> None:
        with self.assertRaises(ValueError):
            check_keystone(MountConfig(mount=90, mirror=False, fov_h=95.0, keystone=-0.22))


if __name__ == "__main__":
    unittest.main()
