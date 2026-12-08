"""A part's settings file in the panel: the menu's actions, the comparison (values changed, saved, reverted) and the
discard question. The app is a link that loads and saves on the same tree, as the app's values reach the mirror."""

import json
import tempfile
import unittest
from enum import IntEnum
from typing import Any, Callable

from modules.settings import BaseSettings, Field, Group, GroupList, SettingsStore

from ..settings_file import SettingsFile


class Flow(BaseSettings):
    gain: Field[float] = Field(1.0)


class Shape(IntEnum):
    LINE = 0
    DOT = 1


class Line(BaseSettings):
    width: Field[float] = Field(1.0)


class Setup(BaseSettings):
    width: Field[int] = Field(640, access=Field.INIT)
    speed: Field[float] = Field(1.0)
    fps: Field[float] = Field(0.0, access=Field.DISPLAY)
    files: Field[list[str]] = Field([""], access=Field.DISPLAY)
    flow: Group[Flow] = Group(Flow, files=True)
    layers = GroupList({Shape.LINE: Line, Shape.DOT: Line}, default=[Shape.LINE])


class Root(BaseSettings):
    setup: Group[Setup] = Group(Setup)


class App:
    """The app's side of the link: loads and saves on *root* through the store."""

    def __init__(self, store: SettingsStore, root: BaseSettings) -> None:
        self.store = store
        self.root = root

    def load(self, part: str, name: str) -> bool:
        return self.store.load(self.root, part, name)

    def save(self, part: str, name: str) -> bool:
        self.store.save(self.root, part, name)
        return True


class TestSettingsFile(unittest.TestCase):

    def setUp(self) -> None:
        self.store = SettingsStore(tempfile.mkdtemp(), "studio")
        self.root = Root()
        self.app = App(self.store, self.root)
        self.store.save(self.root, "setup", "studio")
        self.store.save(self.root, "flow", "studio")
        self.file = SettingsFile(self.app, self.store, self.root, "setup")
        self.told: list[tuple[str | None, bool]] = []
        self.file.on_change.add_callback(lambda: self.told.append((self.file.name, self.file.changed)))

    def write(self, settings: BaseSettings, name: str, value: Any) -> None:
        """A write to the mirror, from the page or the app, and the panel's next check."""
        setattr(settings, name, value)
        self.file.touch()
        self.file.check()

    # -- the comparison --------------------------------------------------------

    def test_the_default_file_is_loaded_and_unchanged(self) -> None:
        self.assertEqual(self.file.name, "studio")
        self.assertFalse(self.file.changed)

    def test_a_changed_value_is_a_change_and_is_told(self) -> None:
        self.write(self.root.setup, "speed", 2.0)
        self.assertTrue(self.file.changed)
        self.assertEqual(self.told, [("studio", True)])

    def test_the_changed_fields_paths(self) -> None:
        self.write(self.root.setup, "speed", 2.0)
        self.assertEqual(self.file.paths, {"setup.speed"})
        tab = SettingsFile(self.app, self.store, self.root, "flow")
        self.root.setup.flow.gain = 3.0
        tab.touch()
        tab.check()
        self.assertEqual(tab.paths, {"setup.flow.gain"})

    def test_a_list_childs_value_is_a_change_at_its_path(self) -> None:
        child_id = self.root.setup.layers.ids()[0]
        self.write(self.root.setup.layers.children[child_id], "width", 2.0)
        self.assertEqual(self.file.paths, {f"setup.layers.{child_id}.width"})

    def test_an_added_or_moved_list_child_is_a_change_of_the_list(self) -> None:
        layers = self.root.setup.layers
        dot = layers.add(Shape.DOT)
        self.file.touch()
        self.file.check()
        self.assertEqual(self.file.paths, {"setup.layers"})
        layers.remove(dot)
        self.file.touch()
        self.file.check()
        self.assertFalse(self.file.changed)

    def test_save_and_load_clear_the_paths(self) -> None:
        self.write(self.root.setup, "speed", 2.0)
        self.assertTrue(self.file.save())
        self.assertEqual(self.file.paths, frozenset())
        self.write(self.root.setup, "speed", 3.0)
        self.file.load("studio")
        self.assertEqual(self.file.paths, frozenset())

    def test_the_value_set_back_is_no_change(self) -> None:
        self.write(self.root.setup, "speed", 2.0)
        self.write(self.root.setup, "speed", 1.0)
        self.assertFalse(self.file.changed)

    def test_saved_is_no_change(self) -> None:
        self.write(self.root.setup, "speed", 2.0)
        self.assertTrue(self.file.save())
        self.assertFalse(self.file.changed)
        self.assertEqual(self.told[-1], ("studio", False))

    def test_reverted_is_no_change_and_loads_the_file(self) -> None:
        self.write(self.root.setup, "speed", 2.0)
        asked, done = self.revert()
        asked[0]()
        self.assertEqual(done, [True])
        self.assertEqual(self.root.setup.speed, 1.0)
        self.assertFalse(self.file.changed)

    def test_a_read_or_init_value_is_no_change(self) -> None:
        self.write(self.root.setup, "fps", 60.0)
        self.write(self.root.setup, "width", 1280)
        self.assertFalse(self.file.changed)

    def test_an_older_file_s_read_value_is_no_change(self) -> None:
        path = self.store.path("setup", "studio")
        data = json.loads(path.read_text(encoding="utf-8"))
        data["files"] = ["a.cube"]                  # saved before the field became DISPLAY
        path.write_text(json.dumps(data), encoding="utf-8")
        self.file.load("studio")
        self.write(self.root.setup, "files", ["", "b.cube"])
        self.assertFalse(self.file.changed)

    def test_another_part_s_value_is_no_change(self) -> None:
        self.write(self.root.setup.flow, "gain", 3.0)
        self.assertFalse(self.file.changed)
        tab = SettingsFile(self.app, self.store, self.root, "flow")
        self.assertTrue(tab.changed)

    def test_no_check_without_a_write(self) -> None:
        self.root.setup.speed = 2.0
        self.file.check()
        self.assertFalse(self.file.changed)

    # -- the menu's actions ----------------------------------------------------

    def test_save_as_makes_the_new_file_the_loaded_one(self) -> None:
        self.write(self.root.setup, "speed", 2.0)
        self.assertTrue(self.file.save_as("show"))
        self.assertEqual(self.file.name, "show")
        self.assertFalse(self.file.changed)
        self.assertEqual(self.file.names(), ["show", "studio"])

    def test_save_as_refuses_a_bad_name(self) -> None:
        with self.assertRaises(ValueError):
            self.file.save_as(".hidden")

    def test_set_as_default(self) -> None:
        self.file.save_as("show")
        self.file.set_default()
        self.assertEqual(self.file.default(), "show")

    def test_save_as_the_default_makes_the_new_file_the_default(self) -> None:
        self.assertTrue(self.file.save_as("show", default=True))
        self.assertEqual(self.file.default(), "show")
        self.assertEqual(self.file.name, "show")

    def test_save_as_without_the_default_keeps_it(self) -> None:
        self.file.save_as("show")
        self.assertEqual(self.file.default(), "studio")

    def test_deleting_the_loaded_file_leaves_none_loaded(self) -> None:
        self.file.save_as("show")
        self.file.delete("show")
        self.assertIsNone(self.file.name)
        self.assertTrue(self.file.changed)
        self.assertEqual(self.file.names(), ["studio"])
        self.assertEqual(self.revert(), ([], [False]))
        self.assertFalse(self.file.save())

    def test_deleting_another_file_keeps_the_loaded_one(self) -> None:
        self.file.save_as("show")
        self.file.save_as("other")
        self.file.delete("show")
        self.assertEqual(self.file.name, "other")
        self.assertEqual(self.file.names(), ["other", "studio"])

    def test_the_default_file_is_not_deleted(self) -> None:
        with self.assertRaises(ValueError):
            self.file.delete("studio")
        self.assertIn("studio", self.file.names())

    def test_no_default_file_is_no_file_loaded(self) -> None:
        self.store.set_default("setup", "missing")
        file = SettingsFile(self.app, self.store, self.root, "setup")
        self.assertIsNone(file.name)
        self.assertTrue(file.changed)

    # -- the discard question --------------------------------------------------

    def pick(self, name: str) -> tuple[list[Callable[[], Any]], list[bool]]:
        asked: list[Callable[[], Any]] = []
        done: list[bool] = []
        self.file.pick(name, asked.append, done.append)
        return asked, done

    def revert(self) -> tuple[list[Callable[[], Any]], list[bool]]:
        asked: list[Callable[[], Any]] = []
        done: list[bool] = []
        self.file.revert(asked.append, done.append)
        return asked, done

    def test_the_loaded_file_is_no_pick(self) -> None:
        self.write(self.root.setup, "speed", 2.0)
        self.assertEqual(self.pick("studio"), ([], []))
        self.assertEqual(self.root.setup.speed, 2.0)
        self.assertTrue(self.file.changed)

    def test_revert_without_changes_loads_at_once(self) -> None:
        self.assertEqual(self.revert(), ([], [True]))

    def test_revert_with_changes_asks_first(self) -> None:
        self.write(self.root.setup, "speed", 2.0)
        asked, done = self.revert()
        self.assertEqual((len(asked), done), (1, []))
        self.assertEqual(self.root.setup.speed, 2.0)

    def test_a_pick_without_changes_loads_at_once(self) -> None:
        self.file.save_as("show")
        asked, done = self.pick("studio")
        self.assertEqual((asked, done), ([], [True]))
        self.assertEqual(self.file.name, "studio")

    def test_a_pick_with_changes_asks_first(self) -> None:
        self.file.save_as("show")
        self.write(self.root.setup, "speed", 2.0)
        asked, done = self.pick("studio")
        self.assertEqual((len(asked), done), (1, []))
        self.assertEqual(self.file.name, "show")
        self.assertEqual(self.root.setup.speed, 2.0)
        asked[0]()
        self.assertEqual(done, [True])
        self.assertEqual(self.file.name, "studio")
        self.assertEqual(self.root.setup.speed, 1.0)
        self.assertFalse(self.file.changed)


if __name__ == "__main__":
    unittest.main()
