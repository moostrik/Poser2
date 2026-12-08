"""hd_trio's settings files load into its settings: no unknown key, no value refused; every kind of monitor has its settings."""

import unittest
from pathlib import Path

from apps.hd_trio.settings import MONITORS, Monitor, Settings
from modules.settings import BaseSettings, Field, Group, SettingsStore

STORE: SettingsStore = SettingsStore(Path(__file__).resolve().parents[1] / 'data' / 'settings')


class SettingsFilesTest(unittest.TestCase):
    def test_every_file_loads(self) -> None:
        for group in ('setup', 'viewports'):
            names: list[str] = STORE.scan(group)
            self.assertTrue(names)
            for name in names:
                with self.subTest(group=group, name=name), self.assertNoLogs('modules.settings', level='WARNING'):
                    self.assertTrue(STORE.load(Settings(), group, name))

    def test_every_kind_of_monitor_has_its_settings(self) -> None:
        self.assertEqual(list(MONITORS), list(Monitor))

    def test_the_pinned_readouts(self) -> None:
        def pinned(settings: BaseSettings) -> list[str]:
            names = [field.label or name for name, field in settings.fields.items() if field.pinned is not None and field.access == Field.DISPLAY]
            for name, child in settings.children.items():
                group = getattr(type(settings), name, None)
                names += pinned(child) if not isinstance(group, Group) or group.pinned else []
            return names
        self.assertCountEqual(pinned(Settings()), ['camera', 'perception', 'drops', 'output', 'Segmentations', 'Poses'])


if __name__ == '__main__':
    unittest.main()
