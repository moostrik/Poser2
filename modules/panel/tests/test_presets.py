"""A group's presets in the panel: the preset each group path has checked, shared by every client, and a delete. The
app is a link that loads and saves on the same tree, as the app's values reach the mirror."""

import tempfile
import unittest
from pathlib import Path

from modules.settings import BaseSettings, Field, Group, SettingsStore

from ..presets import Presets


class Motion(BaseSettings):
    gain: Field[float] = Field(1.0)


class Root(BaseSettings):
    near: Group[Motion] = Group(Motion, presets=True)
    far: Group[Motion] = Group(Motion, presets=True)


class App:
    """The app's side of the link: loads and saves presets on *root* through the store."""

    def __init__(self, store: SettingsStore, root: BaseSettings) -> None:
        self.store = store
        self.root = root

    def load(self, part: str, name: str) -> bool:
        return False

    def save(self, part: str, name: str) -> bool:
        return False

    def load_preset(self, path: str, name: str) -> bool:
        return self.store.load_preset(self.root, path, name)

    def save_preset(self, path: str, name: str) -> bool:
        self.store.save_preset(self.root, path, name)
        return True


class TestPresets(unittest.TestCase):

    def setUp(self) -> None:
        self.store = SettingsStore(Path(self.enterContext(tempfile.TemporaryDirectory())) / "settings")
        self.root = Root()
        self.presets = Presets(App(self.store, self.root), self.store, self.root)
        self.told: list[None] = []
        self.presets.on_change.add_callback(lambda: self.told.append(None))

    def test_none_is_checked_at_first(self) -> None:
        self.assertIsNone(self.presets.checked("near"))
        self.assertEqual(self.presets.names("near"), [])

    def test_a_save_checks_the_preset_at_its_path_alone(self) -> None:
        self.root.near.gain = 2.0
        self.assertTrue(self.presets.save("near", "calm"))
        self.assertEqual((self.presets.checked("near"), self.presets.checked("far")), ("calm", None))
        self.assertEqual(self.presets.names("far"), ["calm"])        # one class, one list
        self.assertEqual(len(self.told), 1)

    def test_a_load_sets_the_group_and_checks_the_preset(self) -> None:
        self.root.near.gain = 2.0
        self.presets.save("near", "calm")
        self.assertTrue(self.presets.load("far", "calm"))
        self.assertEqual(self.root.far.gain, 2.0)
        self.assertEqual(self.presets.checked("far"), "calm")

    def test_a_missing_preset_checks_nothing(self) -> None:
        with self.assertLogs("modules.settings.store", "WARNING"):
            self.assertFalse(self.presets.load("near", "missing"))
        self.assertIsNone(self.presets.checked("near"))

    def test_a_bad_name_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.presets.save("near", ".hidden")

    def test_a_delete_unchecks_it_everywhere(self) -> None:
        self.presets.save("near", "calm")
        self.presets.load("far", "calm")
        self.presets.delete("near", "calm")
        self.assertEqual((self.presets.checked("near"), self.presets.checked("far")), (None, None))
        self.assertEqual(self.presets.names("near"), [])


if __name__ == "__main__":
    unittest.main()
