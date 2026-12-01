"""The viewers' stacks: the order by z, chain and number, a monitor put on top, the number of viewers, and what is shown."""

import unittest

from modules.render import MonitorSettings, PlacedMonitor, ShowMonitor, Viewer, ViewerCount, Viewers, ViewersSettings
from modules.settings import BaseSettings, Field

LEFT, RIGHT = Viewer.VIEWER_0, Viewer.VIEWER_1


def monitor(place: int, number: int = 0, viewer: Viewer = LEFT, z: int = 0, enabled: bool = True) -> PlacedMonitor:
    return PlacedMonitor(place=place, number=number, settings=MonitorSettings(enabled=enabled, viewer=viewer, z=z))


class Fluid(BaseSettings):
    show = Field(True)


class StackTest(unittest.TestCase):
    def test_a_stack_is_ordered_by_z_then_the_chain_then_the_number(self) -> None:
        low, first, second = monitor(0), monitor(1, 0), monitor(1, 1)
        later, over = monitor(2), monitor(0, 1, z=1)
        viewers = Viewers(ViewersSettings(), [over, first, second, later, low])
        self.assertEqual(viewers.stacks, [[low, first, second, later, over], []])

    def test_a_former_stage_goes_over_a_latter_by_its_z(self) -> None:
        former, latter = monitor(0), monitor(1)
        viewers = Viewers(ViewersSettings(), [former, latter])
        self.assertEqual(viewers.stacks[0], [former, latter])
        former.settings.z = 1
        viewers.update()
        self.assertEqual(viewers.stacks[0], [latter, former])

    def test_a_monitor_that_is_on_is_in_its_viewer(self) -> None:
        left, off, right = monitor(0), monitor(1, enabled=False), monitor(2, viewer=RIGHT)
        viewers = Viewers(ViewersSettings(), [left, off, right])
        self.assertEqual(viewers.stacks, [[left], [right]])
        self.assertEqual(viewers.shown, [left, right])

    def test_a_z_under_0_is_raised_to_0(self) -> None:
        low = monitor(0, z=-3)
        Viewers(ViewersSettings(), [low])
        self.assertEqual(low.settings.z, 0)


class ShowTest(unittest.TestCase):
    def test_the_show_is_in_viewer_0_under_every_monitor_while_its_switch_is_on(self) -> None:
        fluid = Fluid()
        former, show = monitor(0), ShowMonitor(place=1, settings=fluid)
        viewers = Viewers(ViewersSettings(), [former, show])
        self.assertEqual(viewers.stacks, [[show, former], []])
        fluid.show = False
        viewers.update()
        self.assertEqual(viewers.stacks, [[former], []])


class TopTest(unittest.TestCase):
    def test_the_saved_z_stands_at_the_start(self) -> None:
        low, high = monitor(0, z=1), monitor(1, z=3)
        Viewers(ViewersSettings(), [low, high])
        self.assertEqual((low.settings.z, high.settings.z), (1, 3))

    def test_a_monitor_switched_on_goes_on_top(self) -> None:
        former, latter = monitor(0, enabled=False), monitor(1, z=2)
        viewers = Viewers(ViewersSettings(), [former, latter])
        former.settings.enabled = True
        viewers.update()
        self.assertEqual(former.settings.z, 3)
        self.assertEqual(viewers.stacks[0], [latter, former])

    def test_alone_it_gets_z_0_over_the_show(self) -> None:
        only = monitor(0, z=5, enabled=False)
        viewers = Viewers(ViewersSettings(), [only, ShowMonitor(place=1, settings=Fluid())])
        only.settings.enabled = True
        viewers.update()
        self.assertEqual(only.settings.z, 0)

    def test_a_monitor_moved_to_another_viewer_goes_on_top_of_it(self) -> None:
        moved, there = monitor(0), monitor(1, viewer=RIGHT, z=4)
        viewers = Viewers(ViewersSettings(), [moved, there])
        moved.settings.viewer = RIGHT
        viewers.update()
        self.assertEqual(viewers.stacks, [[], [there, moved]])
        self.assertEqual(moved.settings.z, 5)

    def test_from_there_its_z_can_be_changed(self) -> None:
        former, latter = monitor(0, enabled=False), monitor(1, z=2)
        viewers = Viewers(ViewersSettings(), [former, latter])
        former.settings.enabled = True
        viewers.update()
        former.settings.z = 1
        viewers.update()
        self.assertEqual(former.settings.z, 1)
        self.assertEqual(viewers.stacks[0], [former, latter])

    def test_the_z_of_a_loaded_file_stands(self) -> None:
        former, latter = monitor(0, enabled=False), monitor(1, z=2)
        viewers = Viewers(ViewersSettings(), [former, latter])
        former.settings.update_from_dict({'enabled': True, 'z': 1})
        viewers.update()
        viewers.update()
        self.assertEqual(former.settings.z, 1)


class CountTest(unittest.TestCase):
    def test_the_number_of_viewers_changes_live_and_a_monitor_above_it_keeps_its_setting(self) -> None:
        left, right = monitor(0), monitor(1, viewer=RIGHT, z=1)
        settings = ViewersSettings()
        viewers = Viewers(settings, [left, right])
        settings.num_viewers = ViewerCount.VIEWERS_1
        viewers.update()
        self.assertEqual((viewers.stacks, viewers.panels, viewers.shown), ([[left]], [0], [left]))
        self.assertEqual((right.settings.enabled, right.settings.viewer, right.settings.z), (True, RIGHT, 1))
        settings.num_viewers = ViewerCount.VIEWERS_4
        viewers.update()
        self.assertEqual((viewers.stacks, viewers.panels), ([[left], [right], [], []], [0, 1, 2, 3]))
        self.assertEqual(right.settings.z, 1)

    def test_a_list_of_switches_takes_the_number_of_the_viewers_there_can_be(self) -> None:
        viewers = Viewers(ViewersSettings(enabled=[True, False]), [])
        self.assertEqual(viewers.settings.enabled, [True, False, False, False])


class ShownTest(unittest.TestCase):
    def test_a_viewer_that_is_off_has_no_panel_and_shows_nothing(self) -> None:
        output, right = monitor(0), monitor(1, viewer=RIGHT)
        viewers = Viewers(ViewersSettings(enabled=[True, False]), [output, right])
        self.assertEqual(viewers.panels, [0])
        self.assertEqual(viewers.shown, [output])

    def test_the_output_is_shown_without_its_panel(self) -> None:
        output, right = monitor(0), monitor(1, viewer=RIGHT)
        viewers = Viewers(ViewersSettings(enabled=[False, True]), [output, right])
        self.assertEqual(viewers.panels, [1])
        self.assertEqual(viewers.shown, [output, right])


if __name__ == '__main__':
    unittest.main()
