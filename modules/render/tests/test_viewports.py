"""The viewports' stacks: each list's order, the monitors made and gone with the lists' children, the viewports in the
main window, and what is shown; and the slot-based viewports."""

import unittest
from enum import IntEnum

from modules.render import EmptyLayerSettings, Monitor, SlotViewports, Viewports, ViewportSettings, ViewportsSettings
from modules.settings import BaseSettings, Field, Group, GroupList, Widget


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


def make(settings: Groups) -> tuple[SlotViewports[Shown], dict[Shown, Monitor]]:
    monitors: dict[Shown, Monitor] = {name: Monitor(place=name.value) for name in Shown}
    return SlotViewports(settings, monitors), monitors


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



class Look(BaseSettings):
    scale = Field(1.0)


class Listed(ViewportSettings):
    layers = GroupList({Shown.FINAL: EmptyLayerSettings, Shown.MOTION_0: Look, Shown.POSE: Look})


class ListGroups(ViewportsSettings):
    viewport_0 = Group(Listed, defaults={'layers': [Shown.FINAL]})
    viewport_1 = Group(Listed)
    viewport_2 = Group(Listed)
    viewport_3 = Group(Listed)


class GroupListTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = ListGroups()
        self.settings.initialize()
        self.made: list[tuple[Shown, BaseSettings]] = []

        def make(kind, settings: BaseSettings) -> Monitor:
            self.made.append((Shown(kind), settings))
            return Monitor(place=Shown(kind).value, owned=kind != Shown.FINAL)

        self.viewports = Viewports(self.settings, make)

    def test_a_monitor_is_made_for_each_child_with_its_settings(self) -> None:
        final_id = self.settings.viewport_0.layers.ids()[0]
        self.assertEqual(self.made, [(Shown.FINAL, self.settings.viewport_0.layers.children[final_id])])
        self.assertEqual(self.viewports.stacks[0], [self.viewports.monitors[final_id]])

    def test_a_new_child_is_added_and_a_removed_one_goes(self) -> None:
        layers = self.settings.viewport_1.layers
        child_id = layers.add(Shown.POSE)
        changes = self.viewports.update()
        self.assertEqual(changes.added, [self.viewports.monitors[child_id]])
        self.assertEqual(changes.removed, [])
        pose = self.viewports.monitors[child_id]
        layers.remove(child_id)
        self.assertEqual(self.viewports.update(), ([], [pose]))

    def test_a_child_moved_to_another_list_keeps_its_monitor(self) -> None:
        motion_id = self.settings.viewport_1.layers.add(Shown.MOTION_0)
        self.viewports.update()
        motion = self.viewports.monitors[motion_id]
        child = self.settings.viewport_1.layers.remove(motion_id)
        self.settings.viewport_2.layers.insert(motion_id, Shown.MOTION_0, child)
        self.assertEqual(self.viewports.update(), ([], []))
        self.assertEqual(self.viewports.stacks[2], [motion])

    def test_a_load_makes_its_monitors_again(self) -> None:
        old = self.viewports.stacks[0][0]
        self.settings.update_from_dict(self.settings.to_dict())     # the same ids, new children
        changes = self.viewports.update()
        self.assertEqual((len(changes.added), changes.removed), (1, [old]))

    def test_two_of_a_kind_are_two_monitors(self) -> None:
        layers = self.settings.viewport_1.layers
        layers.add(Shown.POSE)
        layers.add(Shown.POSE)
        self.viewports.update()
        self.assertEqual(len(set(map(id, self.viewports.stacks[1]))), 2)

    def test_the_panels_and_the_shown_in_the_chain_s_order(self) -> None:
        self.settings.viewport_2.layers.add(Shown.POSE)
        self.settings.viewport_3.layers.add(Shown.MOTION_0)
        self.settings.viewport_3.enabled = False
        self.viewports.update()
        self.assertEqual(self.viewports.panels, [0, 2])
        self.assertEqual([monitor.place for monitor in self.viewports.shown], [Shown.FINAL, Shown.POSE])
        self.settings.viewport_0.enabled = False
        self.viewports.update()
        self.assertEqual([monitor.place for monitor in self.viewports.shown], [Shown.FINAL, Shown.POSE])     # the output's always


if __name__ == '__main__':
    unittest.main()
