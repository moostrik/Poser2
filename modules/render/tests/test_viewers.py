"""The viewers' stacks: the order by z, chain and number, the switches fit to the viewers, and what is shown."""

import unittest

from modules.render import MonitorSettings, PlacedMonitor, ShowMonitor, Viewers, ViewersSettings
from modules.settings import BaseSettings, Field


def monitor(place: int, number: int, viewers: list[bool], z: int = 0) -> PlacedMonitor:
    return PlacedMonitor(place=place, number=number, settings=MonitorSettings(viewers=viewers, z=z))


class Fluid(BaseSettings):
    show = Field(True)


class StackTest(unittest.TestCase):
    def test_a_stack_is_ordered_by_z_then_the_chain_then_the_number(self) -> None:
        low = monitor(0, 0, [True])
        first, second = monitor(1, 0, [True]), monitor(1, 1, [True])
        later = monitor(2, 0, [True])
        over = monitor(0, 1, [True], z=1)
        viewers = Viewers(ViewersSettings(num_viewers=1), [over, first, second, later, low])
        self.assertEqual(viewers.stacks, [[low, first, second, later, over]])

    def test_a_former_stage_goes_over_a_latter_by_its_z(self) -> None:
        former, latter = monitor(0, 0, [True]), monitor(1, 0, [True])
        viewers = Viewers(ViewersSettings(num_viewers=1), [former, latter])
        self.assertEqual(viewers.stacks[0], [former, latter])
        former.settings.z = 1
        viewers.update()
        self.assertEqual(viewers.stacks[0], [latter, former])

    def test_a_monitor_is_in_the_viewers_whose_switch_is_on(self) -> None:
        both, none, right = monitor(0, 0, [True, True]), monitor(1, 0, [False, False]), monitor(2, 0, [False, True])
        viewers = Viewers(ViewersSettings(), [both, none, right])
        self.assertEqual(viewers.stacks, [[both], [both, right]])
        self.assertEqual(viewers.shown, [both, right])


class ShowTest(unittest.TestCase):
    def test_the_show_is_in_viewer_0_under_every_monitor_while_its_switch_is_on(self) -> None:
        fluid = Fluid()
        former, show = monitor(0, 0, [True, True]), ShowMonitor(place=1, settings=fluid)
        viewers = Viewers(ViewersSettings(), [former, show])
        self.assertEqual(viewers.stacks, [[show, former], [former]])
        fluid.show = False
        viewers.update()
        self.assertEqual(viewers.stacks, [[former], [former]])

    def test_a_z_under_0_is_raised_to_0(self) -> None:
        low = monitor(0, 0, [True], z=-3)
        Viewers(ViewersSettings(), [low])
        self.assertEqual(low.settings.z, 0)


class SwitchesTest(unittest.TestCase):
    def test_a_list_of_switches_takes_the_number_of_viewers(self) -> None:
        short, long = monitor(0, 0, [True]), monitor(1, 0, [False, True, True, True])
        viewers = Viewers(ViewersSettings(num_viewers=3), [short, long])
        self.assertEqual(short.settings.viewers, [True, False, False])
        self.assertEqual(long.settings.viewers, [False, True, True])
        self.assertEqual(viewers.settings.enabled, [True, True, False])
        self.assertEqual(viewers.stacks, [[short], [long], [long]])


class ShownTest(unittest.TestCase):
    def test_a_viewer_that_is_off_has_no_panel_and_shows_nothing(self) -> None:
        output, right = monitor(0, 0, [True, False]), monitor(1, 0, [False, True])
        viewers = Viewers(ViewersSettings(enabled=[True, False]), [output, right])
        self.assertEqual(viewers.panels, [0])
        self.assertEqual(viewers.shown, [output])

    def test_the_output_is_shown_without_its_panel(self) -> None:
        output, right = monitor(0, 0, [True, False]), monitor(1, 0, [False, True])
        viewers = Viewers(ViewersSettings(enabled=[False, True]), [output, right])
        self.assertEqual(viewers.panels, [1])
        self.assertEqual(viewers.shown, [output, right])


if __name__ == '__main__':
    unittest.main()
