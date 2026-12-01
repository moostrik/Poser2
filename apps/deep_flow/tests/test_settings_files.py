"""deep_flow's settings files load into its settings: no unknown key, no value refused, and every monitor has a switch
for each viewer."""

import unittest
from pathlib import Path

from apps.deep_flow.settings import Settings
from modules.render import MonitorSettings
from modules.settings import BaseSettings, SettingsStore

STORE: SettingsStore = SettingsStore(Path(__file__).resolve().parents[1] / 'data' / 'settings')


def monitors(settings: BaseSettings) -> list[MonitorSettings]:
    """Every monitor's settings down the tree."""
    found: list[MonitorSettings] = [settings] if isinstance(settings, MonitorSettings) else []
    for child in settings.children.values():
        found.extend(monitors(child))
    return found


class SettingsFilesTest(unittest.TestCase):
    def test_every_file_loads(self) -> None:
        for group in ('setup', 'flow'):
            names: list[str] = STORE.scan(group)
            self.assertTrue(names)
            for name in names:
                with self.subTest(group=group, name=name), self.assertNoLogs('modules.settings', level='WARNING'):
                    settings = Settings()
                    self.assertTrue(STORE.load(settings, group, name))
                    for monitor in monitors(settings):
                        self.assertEqual(len(monitor.viewers), settings.setup.render.viewers.num_viewers)

    def test_every_stage_has_two_monitors(self) -> None:
        settings = Settings()
        for stage in (*settings.flow.children.values(), settings.setup.render.pose):
            self.assertTrue({'monitor_0', 'monitor_1'} <= set(stage.children))


if __name__ == '__main__':
    unittest.main()
