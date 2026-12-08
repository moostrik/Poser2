"""GroupList: an ordered list of child settings instances, each of a kind, by stable ids."""

import logging
import unittest
from enum import IntEnum

from modules.settings import BaseSettings, Field, Group, GroupList, Kind, ListChange, ListOp, SettingsList, Widget, mirror


class Shape(IntEnum):
    LINE = 0
    DOT = 1


class Inner(BaseSettings):
    alpha = Field(1.0)


class Line(BaseSettings):
    names = Field([""], access=Field.DISPLAY, visible=False)
    texture = Field("output.velocity", widget=Widget.path_select, options=names)
    width = Field(1.0)
    size = Field(4, access=Field.INIT)
    inner = Group(Inner)


class Dot(BaseSettings):
    radius = Field(2.0)
    alpha = Field(1.0)
    inner = Group(Inner, share=[alpha])     # a share inside a child stays


class Holder(BaseSettings):
    enabled = Field(True)
    layers = GroupList({Shape.LINE: Kind(Line, {"texture": "output.density", "inner.alpha": 0.5}), Shape.DOT: Dot},
                       default=[Shape.LINE], switch="enabled", description="The shapes drawn")


class Root(BaseSettings):
    first = Group(Holder)
    second = Group(Holder, defaults={"layers": [Shape.DOT, Shape.DOT]})


class TestBuild(unittest.TestCase):
    def test_a_list_holds_its_default_kinds_and_a_group_can_name_others(self):
        root = Root()
        self.assertIsInstance(root.first.layers, SettingsList)
        self.assertEqual([kind for _, kind, _ in root.first.layers.items()], [Shape.LINE])
        self.assertEqual([kind for _, kind, _ in root.second.layers.items()], [Shape.DOT, Shape.DOT])

    def test_ids_are_unique_and_have_no_dot(self):
        root = Root()
        ids = root.first.layers.ids() + root.second.layers.ids()
        self.assertEqual(len(set(ids)), len(ids))
        self.assertFalse(any("." in i for i in ids))

    def test_a_new_child_takes_its_kinds_starting_values(self):
        line = next(iter(Root().first.layers.children.values()))
        assert isinstance(line, Line)
        self.assertEqual((line.texture, line.inner.alpha), ("output.density", 0.5))
        self.assertEqual(Line.texture.default, "output.velocity")     # the field's own default stays

    def test_a_share_inside_a_child_stays(self):
        root = Root()
        dot = root.second.layers.children[root.second.layers.ids()[0]]
        dot.alpha = 0.25
        self.assertEqual(dot.inner.alpha, 0.25)

    def test_the_list_cannot_be_replaced(self):
        with self.assertRaises(AttributeError):
            Root().first.layers = None

    def test_a_share_across_a_childs_edge_is_refused(self):
        class Outer(BaseSettings):
            width = Field(1.0)
            holder = Group(Holder, share=[width.as_("layers.x.width")])
        with self.assertRaises(TypeError):
            Outer()


class TestChanges(unittest.TestCase):
    def setUp(self):
        self.list = Root().first.layers
        self.changes: list[ListChange] = []
        self.list.on_change.add_callback(self.changes.append)

    def test_add_remove_and_move_keep_the_order_and_tell_each(self):
        first = self.list.ids()[0]
        dot = self.list.add(Shape.DOT)
        line = self.list.add("LINE", 0)
        self.assertEqual(self.list.ids(), [line, first, dot])
        self.list.move(dot, 0)
        self.assertEqual(self.list.ids(), [dot, line, first])
        self.list.remove(line)
        self.assertEqual(self.list.ids(), [dot, first])
        self.assertEqual([(c.op, c.id, c.index) for c in self.changes],
                         [(ListOp.ADD, dot, 1), (ListOp.ADD, line, 0), (ListOp.MOVE, dot, 0), (ListOp.REMOVE, line, 0)])

    def test_a_moved_child_keeps_its_id_and_values(self):
        other = Root().second.layers
        child_id = self.list.ids()[0]
        child = self.list.remove(child_id)
        child.width = 3.0
        other.insert(child_id, Shape.LINE, child, 1)
        self.assertIs(other.children[child_id], child)
        self.assertEqual(other.index(child_id), 1)

    def test_a_child_is_on_until_turned_off_and_tells_it(self):
        child_id = self.list.ids()[0]
        self.assertTrue(self.list.is_enabled(child_id))
        self.list.set_enabled(child_id, False)
        self.list.set_enabled(child_id, False)      # no change: told once
        self.assertFalse(self.list.is_enabled(child_id))
        self.assertEqual([(c.op, c.id) for c in self.changes], [(ListOp.ENABLE, child_id)])
        with self.assertRaises(KeyError):
            self.list.set_enabled("nobody", True)

    def test_a_moved_child_keeps_being_off(self):
        other = Root().second.layers
        child_id = self.list.ids()[0]
        self.list.set_enabled(child_id, False)
        enabled = self.list.is_enabled(child_id)
        other.insert(child_id, Shape.LINE, self.list.remove(child_id), 0, enabled)
        self.assertFalse(other.is_enabled(child_id))

    def test_an_id_held_already_is_refused(self):
        with self.assertRaises(KeyError):
            self.list.add(Shape.DOT, id_=self.list.ids()[0])

    def test_an_unknown_kind_is_refused(self):
        with self.assertRaises(KeyError):
            self.list.add("SQUARE")

    def test_a_reader_gets_a_copy(self):
        items = self.list.items()
        self.list.add(Shape.DOT)
        self.assertEqual(len(items), 1)

    def test_a_new_child_is_initialized_and_inactive_like_its_list(self):
        root = Root()
        root.first.set_inactive()
        root.initialize()
        child_id = root.first.layers.add(Shape.LINE)
        child = root.first.layers.children[child_id]
        self.assertTrue(child.inactive)
        with self.assertRaises(AttributeError):
            child.size = 8


class TestFiles(unittest.TestCase):
    def test_a_list_is_saved_as_its_children_in_order(self):
        root = Root()
        line_id = root.first.layers.ids()[0]
        dot_id = root.first.layers.add(Shape.DOT)
        data = root.to_dict()["first"]["layers"]
        self.assertEqual([(item["id"], item["kind"], item["enabled"]) for item in data],
                         [(line_id, "LINE", True), (dot_id, "DOT", True)])
        self.assertEqual(data[0]["texture"], "output.density")
        self.assertNotIn("names", data[0])      # a DISPLAY field is not saved

    def test_a_load_replaces_the_children(self):
        root = Root()
        root.update_from_dict({"first": {"layers": [{"id": "a", "kind": "DOT", "radius": 5.0},
                                                     {"id": "b", "kind": "LINE"}]}})
        layers = root.first.layers
        self.assertEqual(layers.ids(), ["a", "b"])
        self.assertEqual(layers.children["a"].radius, 5.0)
        self.assertEqual(layers.children["b"].texture, "output.density")    # its kind's starting value

    def test_a_child_off_is_saved_and_loads_off_and_one_without_enabled_loads_on(self):
        root = Root()
        root.update_from_dict({"first": {"layers": [{"id": "a", "kind": "DOT", "enabled": False},
                                                     {"id": "b", "kind": "LINE"}]}})
        layers = root.first.layers
        self.assertEqual([layers.is_enabled("a"), layers.is_enabled("b")], [False, True])
        self.assertEqual([item["enabled"] for item in root.to_dict()["first"]["layers"]], [False, True])

    def test_a_saved_tree_loads_back_the_same(self):
        root = Root()
        root.second.layers.children[root.second.layers.ids()[1]].radius = 9.0
        root.second.layers.set_enabled(root.second.layers.ids()[0], False)
        again = Root()
        again.update_from_dict(root.to_dict())
        self.assertEqual(again.to_dict(), root.to_dict())

    def test_a_child_without_an_id_gets_one_and_an_unknown_kind_is_skipped(self):
        root = Root()
        with self.assertLogs("modules.settings.settings_list", level=logging.WARNING):
            root.update_from_dict({"first": {"layers": [{"kind": "DOT"}, {"id": "x", "kind": "SQUARE"}]}})
        ids = root.first.layers.ids()
        self.assertEqual(len(ids), 1)
        self.assertTrue(ids[0])

    def test_a_load_tells_a_replace(self):
        root = Root()
        changes: list[ListChange] = []
        root.first.layers.on_change.add_callback(changes.append)
        root.update_from_dict({"first": {"layers": []}})
        self.assertEqual([c.op for c in changes], [ListOp.REPLACE])


class TestMirror(unittest.TestCase):
    def setUp(self):
        self.root = Root()
        self.root.first.layers.add(Shape.DOT)
        self.copy = mirror.build_mirror(mirror.describe(self.root))
        mirror.apply(self.copy, mirror.values(self.root))

    def test_the_kinds_are_described_once(self):
        description = mirror.describe(self.root)
        self.assertEqual(len(description["kinds"]), 1)
        self.assertEqual(set(next(iter(description["kinds"].values()))), {"LINE", "DOT"})

    def test_the_mirror_holds_the_same_children_and_values(self):
        self.assertEqual(mirror.values(self.copy), mirror.values(self.root))     # the mirror's shares are the tree's
        self.assertEqual(mirror.shapes(self.copy), mirror.shapes(self.root))

    def test_a_child_off_is_off_in_the_mirror(self):
        child_id = self.root.first.layers.ids()[0]
        self.root.first.layers.set_enabled(child_id, False)
        mirror.apply_shapes(self.copy, mirror.shapes(self.root))
        layers = mirror.find(self.copy, "first.layers")
        assert isinstance(layers, SettingsList)
        self.assertFalse(layers.is_enabled(child_id))

    def test_a_child_keeps_its_options_reference(self):
        line_id = self.root.first.layers.ids()[0]
        line = mirror.find(self.copy, f"first.layers.{line_id}")
        self.assertIs(line.fields["texture"].options, line.fields["names"])

    def test_a_new_mirror_child_takes_its_kinds_starting_values(self):
        layers = mirror.find(self.copy, "first.layers")
        assert isinstance(layers, SettingsList)
        line_id = layers.add("LINE")
        line = layers.children[line_id]
        self.assertEqual((line.fields["texture"].default, getattr(line, "texture")), ("output.velocity", "output.density"))
        self.assertEqual(mirror.default(self.copy, f"first.layers.{layers.ids()[-1]}", "texture"), "output.density")
        self.assertEqual(mirror.default(self.copy, f"first.layers.{layers.ids()[-1]}.inner", "alpha"), 0.5)

    def test_the_list_hints_travel(self):
        holder = type(self.copy.children["first"])
        layers = getattr(holder, "layers")
        self.assertIsInstance(layers, GroupList)
        self.assertEqual((layers.switch, layers.description), ("enabled", "The shapes drawn"))


class TestValueDiff(unittest.TestCase):
    def setUp(self):
        self.root = Root()
        self.diff = mirror.ValueDiff(self.root)

    def test_nothing_changed(self):
        self.assertEqual((self.diff.lists(), self.diff.changes()), ({}, {}))

    def test_a_load_sends_the_list_whole_then_its_values(self):
        self.root.update_from_dict({"first": {"layers": [{"id": "a", "kind": "DOT", "radius": 5.0}]}})
        self.assertEqual(self.diff.lists(), {"first.layers": [["a", "DOT", True]]})
        changes = self.diff.changes()
        self.assertEqual(changes["first.layers.a"]["radius"], 5.0)
        self.assertEqual(changes["first.layers.a.inner"]["alpha"], 1.0)    # every value, the unchanged too
        self.assertEqual((self.diff.lists(), self.diff.changes()), ({}, {}))

    def test_a_load_of_the_same_children_is_sent_again(self):
        self.root.update_from_dict(self.root.to_dict())     # new instances, the same ids
        self.assertEqual(list(self.diff.lists()), ["first.layers", "second.layers"])

    def test_a_written_change_is_not_sent_back(self):
        child_id = self.root.first.layers.add(Shape.DOT, 0)
        self.diff.list_written("first.layers")
        self.assertEqual((self.diff.lists(), self.diff.changes()), ({}, {}))
        self.root.first.layers.children[child_id].radius = 7.0
        self.assertEqual(self.diff.changes(), {f"first.layers.{child_id}": {"radius": 7.0}})

    def test_a_child_turned_off_sends_the_list_again(self):
        child_id = self.root.first.layers.ids()[0]
        self.root.first.layers.set_enabled(child_id, False)
        self.assertEqual(self.diff.lists()["first.layers"][0], [child_id, "LINE", False])

    def test_a_refused_change_goes_back(self):
        self.diff.resend("first.layers")
        self.assertEqual(list(self.diff.lists()), ["first.layers"])


if __name__ == "__main__":
    unittest.main()
