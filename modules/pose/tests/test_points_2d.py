"""Points2D between its box, the image and a window of it."""

import unittest

import numpy as np

from modules.pose import PointLandmark, Points2D
from modules.utils import Rect

NUM = len(PointLandmark)


def points(x: float, y: float) -> Points2D:
    """Every point at (x, y), the last one missing."""
    values = np.full((NUM, 2), (x, y), dtype=np.float32)
    scores = np.full(NUM, 0.5, dtype=np.float32)
    values[-1], scores[-1] = np.nan, 0.0
    return Points2D(values, scores)


class WindowTest(unittest.TestCase):
    def test_a_point_is_placed_in_the_window(self) -> None:
        placed = points(0.5, 0.25).to_window(Rect(0.25, 0.0, 0.5, 0.5))
        np.testing.assert_allclose(placed.values[:-1], [(0.5, 0.5)] * (NUM - 1))

    def test_a_point_outside_the_window_lies_outside_0_to_1(self) -> None:
        placed = points(0.0, 1.0).to_window(Rect(0.25, 0.0, 0.5, 0.5))
        np.testing.assert_allclose(placed.values[:-1], [(-0.5, 2.0)] * (NUM - 1))

    def test_the_whole_image_changes_nothing(self) -> None:
        np.testing.assert_allclose(points(0.3, 0.7).to_window(Rect(0.0, 0.0, 1.0, 1.0)).values[:-1], [(0.3, 0.7)] * (NUM - 1), rtol=1e-6)

    def test_a_box_that_is_the_window_fills_it(self) -> None:
        box = Rect(0.25, 0.1, 0.5, 0.6)
        np.testing.assert_allclose(points(0.2, 0.9).to_image(box).to_window(box).values[:-1], [(0.2, 0.9)] * (NUM - 1), rtol=1e-5)

    def test_scores_are_kept_and_a_missing_point_stays_missing(self) -> None:
        source = points(0.5, 0.5)
        placed = source.to_window(Rect(0.25, 0.0, 0.5, 0.5))
        np.testing.assert_array_equal(placed.scores, source.scores)
        self.assertTrue(np.isnan(placed.values[-1]).all())

    def test_a_window_without_a_size_holds_no_points(self) -> None:
        for window in (Rect(0.0, 0.0, 0.0, 1.0), Rect(0.0, 0.0, 1.0, 0.0)):
            self.assertEqual(points(0.5, 0.5).to_window(window).valid_count, 0)


if __name__ == '__main__':
    unittest.main()
