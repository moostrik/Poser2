"""The areas of the per-camera tracker as they are drawn: where they lie and where their smallest box stands."""

import unittest

from modules.render.modules.tracker.player_areas_draw import PLAYER_ASPECT, PlayerArea, enter_area, stay_area
from modules.tracker import PlayerGates
from modules.utils import Rect

GATES: PlayerGates = PlayerGates(enter_delay=0.06, enter_center=0.25, enter_height=0.5, enter_bottom=0.2,
                                 stay_center=0.35, stay_height=0.25)


class PlayerAreaTest(unittest.TestCase):
    def assert_rect(self, rect: Rect, x: float, y: float, width: float, height: float) -> None:
        for found, wanted in zip((rect.x, rect.y, rect.width, rect.height), (x, y, width, height)):
            self.assertAlmostEqual(found, wanted)

    def test_the_enter_area_is_the_strip_at_the_bottom(self) -> None:
        self.assert_rect(enter_area(GATES, 1.0).rect, 0.25, 0.8, 0.5, 0.2)

    def test_the_stay_area_is_the_full_height(self) -> None:
        self.assert_rect(stay_area(GATES, 1.0).rect, 0.15, 0.0, 0.7, 1.0)

    def test_the_enter_s_smallest_box_stands_on_the_image_s_bottom_in_its_center(self) -> None:
        width: float = PLAYER_ASPECT * 0.5 / 1.24
        self.assert_rect(enter_area(GATES, 1.24).box, 0.5 - width / 2, 0.5, width, 0.5)

    def test_the_stay_s_smallest_box_is_centered(self) -> None:
        width: float = PLAYER_ASPECT * 0.25 / 1.24
        self.assert_rect(stay_area(GATES, 1.24).box, 0.5 - width / 2, 0.375, width, 0.25)

    def test_a_smallest_box_is_0_4_of_its_height_wide_in_the_image_s_pixels(self) -> None:
        for area in (enter_area, stay_area):
            for width, height in ((992, 800), (1080, 1920)):
                drawn: PlayerArea = area(GATES, width / height)
                self.assertAlmostEqual(drawn.box.width * width, 0.4 * drawn.box.height * height)


if __name__ == '__main__':
    unittest.main()
