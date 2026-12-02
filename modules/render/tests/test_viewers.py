"""The viewers' stacks: each list's order, a monitor in several lists, the viewers used, and what is shown."""

import unittest
from enum import IntEnum

from modules.render import Monitor, Viewers, ViewersSettings
from modules.settings import Field, Widget


class Shown(IntEnum):
    SHOW = 0
    MOTION_0 = 1
    MOTION_1 = 2
    POSE = 3


class Lists(ViewersSettings):
    viewer_0 = Field([Shown.SHOW], widget=Widget.layer_list)
    viewer_1 = Field([], element=Shown, widget=Widget.layer_list)
    viewer_2 = Field([], element=Shown, widget=Widget.layer_list)
    viewer_3 = Field([], element=Shown, widget=Widget.layer_list)


def make(settings: Lists) -> tuple[Viewers[Shown], dict[Shown, Monitor]]:
    monitors: dict[Shown, Monitor] = {name: Monitor(place=name.value) for name in Shown}
    return Viewers(settings, monitors), monitors


class StackTest(unittest.TestCase):
    def test_a_list_s_first_is_the_bottom_of_its_stack(self) -> None:
        viewers, monitors = make(Lists(viewer_0=[Shown.MOTION_1, Shown.SHOW, Shown.POSE]))
        self.assertEqual(viewers.stacks[0], [monitors[Shown.MOTION_1], monitors[Shown.SHOW], monitors[Shown.POSE]])

    def test_a_changed_list_changes_the_stack(self) -> None:
        settings = Lists()
        viewers, monitors = make(settings)
        settings.viewer_0 = [Shown.MOTION_0, Shown.SHOW]
        viewers.update()
        self.assertEqual(viewers.stacks[0], [monitors[Shown.MOTION_0], monitors[Shown.SHOW]])

    def test_a_monitor_in_two_lists_is_in_both_stacks_and_shown_once(self) -> None:
        settings = Lists(viewer_0=[Shown.SHOW, Shown.POSE], viewer_1=[Shown.POSE, Shown.MOTION_0])
        viewers, monitors = make(settings)
        self.assertEqual(viewers.stacks[0], [monitors[Shown.SHOW], monitors[Shown.POSE]])
        self.assertEqual(viewers.stacks[1], [monitors[Shown.POSE], monitors[Shown.MOTION_0]])
        self.assertEqual(viewers.shown, [monitors[Shown.SHOW], monitors[Shown.MOTION_0], monitors[Shown.POSE]])
        self.assertEqual((settings.viewer_0, settings.viewer_1), ([Shown.SHOW, Shown.POSE], [Shown.POSE, Shown.MOTION_0]))

    def test_a_monitor_twice_in_one_list_is_in_its_stack_once_at_its_first_place(self) -> None:
        settings = Lists(viewer_0=[Shown.POSE, Shown.SHOW, Shown.POSE])
        viewers, monitors = make(settings)
        self.assertEqual(viewers.stacks[0], [monitors[Shown.POSE], monitors[Shown.SHOW]])
        self.assertEqual(settings.viewer_0, [Shown.POSE, Shown.SHOW, Shown.POSE])


class UsedTest(unittest.TestCase):
    def test_a_viewer_is_used_while_its_list_holds_a_monitor_and_viewer_0_always(self) -> None:
        settings = Lists(viewer_0=[], viewer_2=[Shown.POSE])
        viewers, _ = make(settings)
        self.assertEqual(viewers.panels, [0, 2])
        settings.viewer_2 = []
        viewers.update()
        self.assertEqual(viewers.panels, [0])

    def test_the_shown_are_the_listed_in_the_chain_s_order(self) -> None:
        viewers, monitors = make(Lists(viewer_0=[Shown.POSE], viewer_3=[Shown.MOTION_0]))
        self.assertEqual(viewers.shown, [monitors[Shown.MOTION_0], monitors[Shown.POSE]])


if __name__ == '__main__':
    unittest.main()
