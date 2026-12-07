"""The viewports' stacks: each list's order, a monitor in several lists, the viewports used, and what is shown."""

import unittest
from enum import IntEnum

from modules.render import Monitor, Viewports, ViewportsSettings
from modules.settings import Field, Widget


class Shown(IntEnum):
    FINAL = 0
    MOTION_0 = 1
    MOTION_1 = 2
    POSE = 3


class Lists(ViewportsSettings):
    viewport_0 = Field([Shown.FINAL], widget=Widget.layer_list)
    viewport_1 = Field([], element=Shown, widget=Widget.layer_list)
    viewport_2 = Field([], element=Shown, widget=Widget.layer_list)
    viewport_3 = Field([], element=Shown, widget=Widget.layer_list)


def make(settings: Lists) -> tuple[Viewports[Shown], dict[Shown, Monitor]]:
    monitors: dict[Shown, Monitor] = {name: Monitor(place=name.value) for name in Shown}
    return Viewports(settings, monitors), monitors


class StackTest(unittest.TestCase):
    def test_a_list_s_first_is_the_bottom_of_its_stack(self) -> None:
        viewports, monitors = make(Lists(viewport_0=[Shown.MOTION_1, Shown.FINAL, Shown.POSE]))
        self.assertEqual(viewports.stacks[0], [monitors[Shown.MOTION_1], monitors[Shown.FINAL], monitors[Shown.POSE]])

    def test_a_changed_list_changes_the_stack(self) -> None:
        settings = Lists()
        viewports, monitors = make(settings)
        settings.viewport_0 = [Shown.MOTION_0, Shown.FINAL]
        viewports.update()
        self.assertEqual(viewports.stacks[0], [monitors[Shown.MOTION_0], monitors[Shown.FINAL]])

    def test_a_monitor_in_two_lists_is_in_both_stacks_and_shown_once(self) -> None:
        settings = Lists(viewport_0=[Shown.FINAL, Shown.POSE], viewport_1=[Shown.POSE, Shown.MOTION_0])
        viewports, monitors = make(settings)
        self.assertEqual(viewports.stacks[0], [monitors[Shown.FINAL], monitors[Shown.POSE]])
        self.assertEqual(viewports.stacks[1], [monitors[Shown.POSE], monitors[Shown.MOTION_0]])
        self.assertEqual(viewports.shown, [monitors[Shown.FINAL], monitors[Shown.MOTION_0], monitors[Shown.POSE]])
        self.assertEqual((settings.viewport_0, settings.viewport_1), ([Shown.FINAL, Shown.POSE], [Shown.POSE, Shown.MOTION_0]))

    def test_a_monitor_twice_in_one_list_is_in_its_stack_once_at_its_first_place(self) -> None:
        settings = Lists(viewport_0=[Shown.POSE, Shown.FINAL, Shown.POSE])
        viewports, monitors = make(settings)
        self.assertEqual(viewports.stacks[0], [monitors[Shown.POSE], monitors[Shown.FINAL]])
        self.assertEqual(settings.viewport_0, [Shown.POSE, Shown.FINAL, Shown.POSE])


class UsedTest(unittest.TestCase):
    def test_a_viewport_is_used_while_its_list_holds_a_monitor_and_viewport_0_always(self) -> None:
        settings = Lists(viewport_0=[], viewport_2=[Shown.POSE])
        viewports, _ = make(settings)
        self.assertEqual(viewports.panels, [0, 2])
        settings.viewport_2 = []
        viewports.update()
        self.assertEqual(viewports.panels, [0])

    def test_the_shown_are_the_listed_in_the_chain_s_order(self) -> None:
        viewports, monitors = make(Lists(viewport_0=[Shown.POSE], viewport_3=[Shown.MOTION_0]))
        self.assertEqual(viewports.shown, [monitors[Shown.MOTION_0], monitors[Shown.POSE]])


if __name__ == '__main__':
    unittest.main()
