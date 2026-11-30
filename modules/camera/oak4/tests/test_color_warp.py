"""The color frame's warp on the camera: its matrix against the reprojection's own map, with the mirror last; no exact
identity. Runs without a device, on a depthai 3 install (`.venv`)."""

import math
import unittest

import numpy as np

from modules.camera import Reprojection, TiltCorrection
from modules.camera.oak4.color_warp import MIN_PERSPECTIVE, Warp

SIZE: tuple[int, int] = (992, 800)
LENS: list[list[float]] = [[597.9, 0.0, 497.5], [0.0, 597.8, 410.9], [0.0, 0.0, 1.0]]


def reprojection(rotation: int, tilt: float, roll: float, lens: list[list[float]] | None = LENS) -> Reprojection | None:
    correction = TiltCorrection(True, rotation=rotation)
    correction.update(tilt, rotation + roll, lens, SIZE)
    return correction.reprojection


class WarpMatrixTest(unittest.TestCase):
    def check(self, straighten: Reprojection | None, mirror: bool) -> None:
        """Each pixel of the straight image at its corners and center, through the matrix back: the source pixel the
        reprojection reads, the mirror undone first, both at their pixels' centers."""
        warp = Warp(straighten, mirror)
        width, height = warp.size(SIZE)
        pixels = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1], [width // 2, height // 2]], float)
        straight = pixels + 0.5
        if mirror:
            straight[:, 0] = width - straight[:, 0]
        source = straight if straighten is None else straighten.source_points(straight)
        read = np.column_stack([pixels, np.ones(5)]) @ np.linalg.inv(warp.matrix(SIZE)).T
        np.testing.assert_allclose(read[:, :2] / read[:, 2:], source - 0.5, atol=1e-3)

    def test_it_is_the_reprojection_s_map_mirrored_last(self) -> None:
        for rotation in (0, 90, 180, 270):
            for tilt, roll in ((math.nan, 0.0), (30.0, 0.0), (-20.0, 5.0)):
                for lens in (LENS, None):
                    for mirror in (False, True):
                        with self.subTest(rotation=rotation, tilt=tilt, roll=roll, lens=lens is not None, mirror=mirror):
                            self.check(reprojection(rotation, tilt, roll, lens), mirror)

    def test_without_a_reprojection_it_is_the_mirror_alone(self) -> None:
        np.testing.assert_allclose(Warp(None, True).matrix(SIZE), [[-1.0, 0.0, 991.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], atol=1e-9)

    def test_no_exact_identity(self) -> None:
        matrix = Warp(None, False).matrix(SIZE)
        self.assertEqual(float(matrix[2, 0]), MIN_PERSPECTIVE)
        matrix[2, 0] = 0.0
        np.testing.assert_allclose(matrix, np.eye(3), atol=1e-12)

    def test_a_quarter_turn_swaps_the_size(self) -> None:
        self.assertEqual(Warp(reprojection(90, 20.0, 0.0), False).size(SIZE), (800, 992))
        self.assertEqual(Warp(None, True).size(SIZE), SIZE)


if __name__ == '__main__':
    unittest.main()
