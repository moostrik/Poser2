"""LayerList on a group list: what a drop, a drag and a remove do to the list, and the rows it builds; no
element is drawn."""

import unittest
from enum import IntEnum
from types import SimpleNamespace
from typing import Any

from modules.settings import BaseSettings, Field, Group, GroupList, SettingsList, mirror

from ..layer_list import LayerList, LayerLists


class Shape(IntEnum):
    FINAL = 0
    MOTION = 1


class Final(BaseSettings):
    pass


class Motion(BaseSettings):
    scale = Field(1.0)


class Viewport(BaseSettings):
    enabled = Field(True)
    layers = GroupList({Shape.FINAL: Final, Shape.MOTION: Motion}, switch="enabled")


class Viewports(BaseSettings):
    viewport_0 = Group(Viewport, defaults={"layers": [Shape.FINAL]})
    viewport_1 = Group(Viewport)
    viewport_2 = Group(Viewport)


class Root(BaseSettings):
    viewports = Group(Viewports)


def bare() -> Any:
    """A LayerList that builds no element: its rows are the ids it would build them for."""
    def build(control: Any) -> None:
        control.container = SimpleNamespace(id=id(control))
        control.use = ""
        control._rebuild()
        control.lists.changed()

    def rebuild(control: Any) -> None:
        control.rows = control.settings_list.ids()

    def show_use(control: Any, *, new: bool, hidden: bool) -> None:
        control.use = "new" if new else "hidden" if hidden else ""

    return type("Bare", (LayerList,), {"build": build, "_rebuild": rebuild, "show_use": show_use})


class TestLayerList(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Root()
        self.root.initialize()
        viewports = self.root.viewports
        self.lists = LayerLists(viewports.viewport_0.layers)
        cls = bare()
        self.output, self.other, self.third = (
            cls(group.layers, name, lambda *_: None, self.lists, owner=group, switch="enabled")
            for name, group in (("Viewport 0", viewports.viewport_0), ("Viewport 1", viewports.viewport_1),
                                ("Viewport 2", viewports.viewport_2)))

    def kinds(self, layer_list: LayerList) -> list[Shape]:
        return [kind for _, kind, _ in layer_list.settings_list.items()]

    def test_every_kind_has_a_chip(self) -> None:
        self.assertEqual(self.lists.kinds, [Shape.FINAL, Shape.MOTION])

    def test_the_lists_in_use_show_then_one_new_list(self) -> None:
        self.assertEqual([self.output.use, self.other.use, self.third.use], ["", "new", "hidden"])
        self.lists._dropped("MOTION", id(self.other), 0)
        self.assertEqual([self.output.use, self.other.use, self.third.use], ["", "", "new"])
        self.other._remove(self.other.rows[0])
        self.assertEqual([self.output.use, self.other.use, self.third.use], ["", "new", "hidden"])

    def test_a_drop_adds_a_new_child_where_it_falls_and_two_of_a_kind_may_sit_in_one_list(self) -> None:
        self.lists._dropped("MOTION", id(self.output), 1)
        self.lists._dropped("MOTION", id(self.output), 0)
        self.lists._dropped("FINAL", id(self.output), 1)
        self.assertEqual(self.kinds(self.output), [Shape.MOTION, Shape.FINAL, Shape.FINAL, Shape.MOTION])
        self.assertEqual(len(set(self.output.rows)), 4)

    def test_a_removed_list_takes_no_place_the_later_lists_move_down(self) -> None:
        self.lists._dropped("MOTION", id(self.other), 0)
        moved = self.other.rows[0]
        self.other._enable(moved, False)
        self.lists._dropped("FINAL", id(self.third), 0)
        last = self.third.rows[0]
        viewports = self.root.viewports
        viewports.viewport_1.enabled = False
        self.lists.remove(self.output)
        self.assertEqual((self.output.rows, self.other.rows, self.third.rows), ([moved], [last], []))
        self.assertFalse(self.output.settings_list.is_enabled(moved))
        self.assertEqual((viewports.viewport_0.enabled, viewports.viewport_1.enabled, viewports.viewport_2.enabled),
                         (False, True, True))
        self.assertEqual([self.output.use, self.other.use, self.third.use], ["", "", "new"])
        self.lists.remove(self.output)
        self.lists.remove(self.output)
        self.assertEqual([self.output.use, self.other.use, self.third.use], ["new", "hidden", "hidden"])

    def test_it_moves_and_removes_a_layer(self) -> None:
        self.lists._dropped("MOTION", id(self.output), 1)
        first, second = self.output.rows
        self.output._moved(1, 0)
        self.assertEqual(self.output.rows, [second, first])
        self.output._remove(second)
        self.assertEqual(self.output.rows, [first])

    def test_a_row_dragged_into_another_list_moves_there_with_its_id_and_settings(self) -> None:
        self.lists._dropped("MOTION", id(self.output), 1)
        child_id = self.output.rows[1]
        child = self.output.settings_list.children[child_id]
        setattr(child, "scale", 3.0)
        self.output._carried(1, id(self.other), 0)
        self.assertEqual(self.other.rows, [child_id])
        self.assertIs(self.other.settings_list.children[child_id], child)
        self.assertTrue(self.other.settings_list.is_enabled(child_id))
        self.assertNotIn(child_id, self.output.rows)
        self.output._carried(0, -1, 0)      # no such list: nothing moves
        self.assertEqual(len(self.output.rows), 1)

    def test_its_eye_turns_a_layer_off_and_a_carried_layer_stays_off(self) -> None:
        child_id = self.output.rows[0]
        self.output._enable(child_id, False)
        self.assertFalse(self.output.settings_list.is_enabled(child_id))
        self.output._carried(0, id(self.other), 0)
        self.assertFalse(self.other.settings_list.is_enabled(child_id))

    def test_a_change_of_the_app_rebuilds_the_rows(self) -> None:
        self.root.viewports.viewport_0.layers.replace([("a", Shape.MOTION), ("b", Shape.FINAL)])
        self.assertEqual(self.output.rows, ["a", "b"])

    def test_a_row_is_the_card_of_its_childs_settings(self) -> None:
        built: list[tuple[str, str, BaseSettings]] = []
        rows: Any = type("Rows", (LayerList,), {"build": lambda control: None})
        control = rows.__new__(rows)
        control.settings_list = self.root.viewports.viewport_0.layers
        control.build_card = lambda child_id, label, settings, header, controls: built.append((child_id, label, settings))
        control.card_controls = []
        control.container = Slot()
        control.list = SimpleNamespace(pad=lambda count: None)
        control.locked = False
        control._rebuild()
        ((child_id, final),) = control.settings_list.children.items()
        self.assertEqual(built, [(child_id, "Final", final)])

    def test_unbind_ends_it(self) -> None:
        self.output.unbind()
        self.root.viewports.viewport_0.layers.add(Shape.MOTION)
        self.assertEqual(len(self.output.rows), 1)
        self.assertNotIn(self.output, self.lists.lists)

    def test_it_works_on_the_mirror(self) -> None:
        copy = mirror.build_mirror(mirror.describe(self.root))
        mirror.apply(copy, mirror.values(self.root))
        layers = mirror.find(copy, "viewports.viewport_0.layers")
        assert isinstance(layers, SettingsList)
        lists = LayerLists(layers)
        control = bare()(layers, "Viewport 0", lambda *_: None, lists)
        self.assertEqual(control.rows, self.root.viewports.viewport_0.layers.ids())
        lists._dropped("MOTION", id(control), 1)
        self.assertEqual(len(control.rows), 2)


class Slot:
    """A container that is a context manager and clears, as a NiceGUI element is."""

    def __enter__(self) -> "Slot":
        return self

    def __exit__(self, *_: Any) -> None:
        pass

    def clear(self) -> None:
        pass


if __name__ == "__main__":
    unittest.main()
