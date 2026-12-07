"""white_space's settings files load into its settings: no unknown key, no value refused, every value kept."""

import json
import unittest
from pathlib import Path
from typing import Any

from apps.white_space.settings import Settings
from modules.settings import BaseSettings, Field, Group, SettingsStore

STORE: SettingsStore = SettingsStore(Path(__file__).resolve().parents[1] / 'data' / 'settings')
MISSING: object = object()


def leaves(node: dict, at: str = "") -> dict[str, Any]:
    """Each value of a settings dict by its dotted path."""
    found: dict[str, Any] = {}
    for key, value in node.items():
        path = f"{at}.{key}" if at else key
        found |= leaves(value, path) if isinstance(value, dict) else {path: value}
    return found


class SettingsFilesTest(unittest.TestCase):
    def test_every_file_loads(self) -> None:
        for group in Settings().children:
            names: list[str] = STORE.scan(group)
            self.assertTrue(names)
            for name in names:
                with self.subTest(group=group, name=name), self.assertNoLogs('modules.settings', level='WARNING'):
                    self.assertTrue(STORE.load(Settings(), group, name))

    def test_every_file_keeps_its_values(self) -> None:
        """Each file loaded gives back every key it holds at its value: no value moved to a place the file does not
        hold, so none falls back to its default."""
        for name in STORE.scan('setup'):
            with self.subTest(name=name):
                settings = Settings()
                STORE.load(settings, 'setup', name)
                stored = json.loads(STORE.path('setup', name).read_text(encoding='utf-8'))
                kept = leaves(settings.to_dict())
                self.assertEqual({path: value for path, value in leaves(stored).items() if kept.get(path, MISSING) != value}, {})

    def test_the_pinned_readouts(self) -> None:
        def pinned(settings: BaseSettings) -> list[str]:
            names = [field.label or name for name, field in settings.fields.items() if field.pinned is not None and field.access == Field.DISPLAY]
            for name, child in settings.children.items():
                group = getattr(type(settings), name, None)
                names += pinned(child) if not isinstance(group, Group) or group.pinned else []
            return names
        self.assertCountEqual(pinned(Settings()), ['camera', 'perception', 'drops', 'output', 'Poses', 'hits', 'Group Sync', 'current', 'players'])


if __name__ == '__main__':
    unittest.main()
