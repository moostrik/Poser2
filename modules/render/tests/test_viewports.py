"""The viewports' stacks: each list's order, the monitors made and gone with the lists' children, the viewports in the
main window, and what is shown."""

import unittest
from enum import IntEnum

from modules.render import EmptyLayerSettings, Monitor, Viewports, ViewportSettings, ViewportsSettings
from modules.settings import BaseSettings, Field, Group, GroupList


class Shown(IntEnum):
    FINAL = 0
    MOTION = 1
    POSE = 2


class Look(BaseSettings):
    scale = Field(1.0)


class Listed(ViewportSettings):
    layers = GroupList({Shown.FINAL: EmptyLayerSettings, Shown.MOTION: Look, Shown.POSE: Look})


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

    def test_a_list_s_first_is_the_bottom_of_its_stack(self) -> None:
        layers = self.settings.viewport_0.layers
        motion_id = layers.add(Shown.MOTION, 0)
        top_id = layers.add(Shown.POSE)
        self.viewports.update()
        self.assertEqual(self.viewports.stacks[0], [self.viewports.monitors[child_id] for child_id in
                                                    (motion_id, layers.ids()[1], top_id)])

    def test_a_new_child_is_added_and_a_removed_one_goes(self) -> None:
        layers = self.settings.viewport_1.layers
        child_id = layers.add(Shown.POSE)
        changes = self.viewports.update()
        self.assertEqual(changes.added, [self.viewports.monitors[child_id]])
        self.assertEqual(changes.removed, [])
        pose = self.viewports.monitors[child_id]
        layers.remove(child_id)
        self.assertEqual(self.viewports.update(), ([], [pose]))

    def test_a_child_turned_off_loses_its_monitor_and_keeps_its_settings(self) -> None:
        layers = self.settings.viewport_1.layers
        child_id = layers.add(Shown.POSE)
        self.viewports.update()
        pose = self.viewports.monitors[child_id]
        child = layers.children[child_id]
        layers.set_enabled(child_id, False)
        self.assertEqual(self.viewports.update(), ([], [pose]))
        self.assertEqual(self.viewports.stacks[1], [])
        self.assertIn(1, self.viewports.panels)     # the viewport keeps its place
        layers.set_enabled(child_id, True)
        self.viewports.update()
        self.assertIs(self.made[-1][1], child)

    def test_a_child_moved_to_another_list_keeps_its_monitor(self) -> None:
        motion_id = self.settings.viewport_1.layers.add(Shown.MOTION)
        self.viewports.update()
        motion = self.viewports.monitors[motion_id]
        child = self.settings.viewport_1.layers.remove(motion_id)
        self.settings.viewport_2.layers.insert(motion_id, Shown.MOTION, child)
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

    def test_a_viewport_that_is_off_leaves_the_main_window_and_keeps_its_stack(self) -> None:
        self.settings.viewport_1.layers.add(Shown.POSE)
        self.settings.viewport_0.enabled = False
        self.settings.viewport_1.enabled = False
        self.viewports.update()
        self.assertEqual(self.viewports.panels, [])
        self.assertEqual([len(stack) for stack in self.viewports.stacks[:2]], [1, 1])  # the output window draws its

    def test_the_panels_and_the_shown_in_the_chain_s_order(self) -> None:
        self.settings.viewport_2.layers.add(Shown.POSE)
        self.settings.viewport_3.layers.add(Shown.MOTION)
        self.settings.viewport_3.enabled = False
        self.viewports.update()
        self.assertEqual(self.viewports.panels, [0, 2])
        self.assertEqual([monitor.place for monitor in self.viewports.shown], [Shown.FINAL, Shown.POSE])
        self.settings.viewport_0.enabled = False
        self.viewports.update()
        self.assertEqual([monitor.place for monitor in self.viewports.shown], [Shown.FINAL, Shown.POSE])     # the output's always


if __name__ == '__main__':
    unittest.main()
