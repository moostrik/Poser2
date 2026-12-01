"""white_space's settings files load into its settings: no unknown key, no value refused."""

import unittest
from pathlib import Path

from apps.white_space.settings import Settings
from modules.settings import SettingsStore

STORE: SettingsStore = SettingsStore(Path(__file__).resolve().parents[1] / 'data' / 'settings')


class SettingsFilesTest(unittest.TestCase):
    def test_every_file_loads(self) -> None:
        for group in Settings().children:
            names: list[str] = STORE.scan(group)
            self.assertTrue(names)
            for name in names:
                with self.subTest(group=group, name=name), self.assertNoLogs('modules.settings', level='WARNING'):
                    self.assertTrue(STORE.load(Settings(), group, name))


if __name__ == '__main__':
    unittest.main()
