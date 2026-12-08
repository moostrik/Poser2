"""The viewports' stacks: each list's order, a monitor in several lists, the viewports in the main window, and what
is shown."""

import unittest
from enum import IntEnum

from modules.render import Monitor, Viewports, ViewportSettings, ViewportsSettings
from modules.settings import Field, Group, Widget


class Shown(IntEnum):
    FINAL = 0
    MOTION_0 = 1
    MOTION_1 = 2
    POSE = 3


class One(ViewportSettings):
    layers = Field([], element=Shown, widget=Widget.layer_list)


class Groups(ViewportsSettings):
    viewport_0 = Group(One, defaults={'layers': [Shown.FINAL]})
    viewport_1 = Group(One)
    viewport_2 = Group(One)
    viewport_3 = Group(One)


def viewport_lists(**lists: list[Shown]) -> Groups:
    """The viewports with these lists, every viewport on."""
    settings = Groups()
    settings.initialize()
    for name, layers in lists.items():
        getattr(settings, name).layers = layers
    return settings


def make(settings: Groups) -> tuple[Viewports[Shown], dict[Shown, Monitor]]:
    monitors: dict[Shown, Monitor] = {name: Monitor(place=name.value) for name in Shown}
    return Viewports(settings, monitors), monitors


class StackTest(unittest.TestCase):
    def test_a_list_s_first_is_the_bottom_of_its_stack(self) -> None:
        viewports, monitors = make(viewport_lists(viewport_0=[Shown.MOTION_1, Shown.FINAL, Shown.POSE]))
        self.assertEqual(viewports.stacks[0], [monitors[Shown.MOTION_1], monitors[Shown.FINAL], monitors[Shown.POSE]])

    def test_a_changed_list_changes_the_stack(self) -> None:
        settings = viewport_lists()
        viewports, monitors = make(settings)
        settings.viewport_0.layers = [Shown.MOTION_0, Shown.FINAL]
        viewports.update()
        self.assertEqual(viewports.stacks[0], [monitors[Shown.MOTION_0], monitors[Shown.FINAL]])

    def test_a_monitor_in_two_lists_is_in_both_stacks_and_shown_once(self) -> None:
        settings = viewport_lists(viewport_0=[Shown.FINAL, Shown.POSE], viewport_1=[Shown.POSE, Shown.MOTION_0])
        viewports, monitors = make(settings)
        self.assertEqual(viewports.stacks[0], [monitors[Shown.FINAL], monitors[Shown.POSE]])
        self.assertEqual(viewports.stacks[1], [monitors[Shown.POSE], monitors[Shown.MOTION_0]])
        self.assertEqual(viewports.shown, [monitors[Shown.FINAL], monitors[Shown.MOTION_0], monitors[Shown.POSE]])
        self.assertEqual((settings.viewport_0.layers, settings.viewport_1.layers), ([Shown.FINAL, Shown.POSE], [Shown.POSE, Shown.MOTION_0]))

    def test_a_monitor_twice_in_one_list_is_in_its_stack_once_at_its_first_place(self) -> None:
        settings = viewport_lists(viewport_0=[Shown.POSE, Shown.FINAL, Shown.POSE])
        viewports, monitors = make(settings)
        self.assertEqual(viewports.stacks[0], [monitors[Shown.POSE], monitors[Shown.FINAL]])
        self.assertEqual(settings.viewport_0.layers, [Shown.POSE, Shown.FINAL, Shown.POSE])


class UsedTest(unittest.TestCase):
    def test_a_viewport_is_in_the_main_window_while_it_is_on_and_holds_a_monitor(self) -> None:
        settings = viewport_lists(viewport_2=[Shown.POSE])
        viewports, _ = make(settings)
        self.assertEqual(viewports.panels, [0, 2])
        settings.viewport_0.layers = []
        settings.viewport_2.layers = []
        viewports.update()
        self.assertEqual(viewports.panels, [])

    def test_a_viewport_that_is_off_leaves_the_main_window_and_keeps_its_stack(self) -> None:
        settings = viewport_lists(viewport_1=[Shown.POSE])
        viewports, monitors = make(settings)
        settings.viewport_0.enabled = False
        settings.viewport_1.enabled = False
        viewports.update()
        self.assertEqual(viewports.panels, [])
        self.assertEqual(viewports.stacks[0], [monitors[Shown.FINAL]])     # the output window and the recording draw it
        self.assertEqual(viewports.stacks[1], [monitors[Shown.POSE]])

    def test_the_output_s_monitors_are_shown_when_it_is_off_and_the_others_only_when_on(self) -> None:
        settings = viewport_lists(viewport_1=[Shown.POSE, Shown.FINAL], viewport_2=[Shown.MOTION_0])
        viewports, monitors = make(settings)
        settings.viewport_0.enabled = False
        settings.viewport_1.enabled = False
        viewports.update()
        self.assertEqual(viewports.shown, [monitors[Shown.FINAL], monitors[Shown.MOTION_0]])

    def test_the_shown_are_the_listed_in_the_chain_s_order(self) -> None:
        viewports, monitors = make(viewport_lists(viewport_0=[Shown.POSE], viewport_3=[Shown.MOTION_0]))
        self.assertEqual(viewports.shown, [monitors[Shown.MOTION_0], monitors[Shown.POSE]])


if __name__ == '__main__':
    unittest.main()
