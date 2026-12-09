"""hd_trio's settings files and presets load into its settings: no unknown key, no value refused; every kind of monitor has its settings."""

import unittest
from pathlib import Path

from apps.hd_trio.settings import MONITORS, Monitor, Settings
from modules.settings import BaseSettings, Field, Group, SettingsStore, mirror

STORE: SettingsStore = SettingsStore(Path(__file__).resolve().parents[1] / 'data' / 'settings')
PRESET_GROUPS: tuple[str, ...] = ('setup.flow', 'setup.render.viewports')


class SettingsFilesTest(unittest.TestCase):
    def test_every_file_loads(self) -> None:
        names: list[str] = STORE.scan()
        self.assertIn(STORE.default(), names)
        for name in names:
            with self.subTest(name=name), self.assertNoLogs('modules.settings', level='WARNING'):
                self.assertTrue(STORE.load(Settings(), name))

    def test_every_preset_loads_into_its_group(self) -> None:
        for path in PRESET_GROUPS:
            settings = Settings()
            names: list[str] = STORE.presets(type(mirror.find(settings, path)).__name__)
            self.assertTrue(names)
            for name in names:
                with self.subTest(path=path, name=name), self.assertNoLogs('modules.settings', level='WARNING'):
                    self.assertTrue(STORE.load_preset(settings, path, name))

    def test_the_viewports_begin_the_render(self) -> None:
        setup = Settings().setup
        self.assertNotIn('viewports', setup.children)
        self.assertEqual(list(setup.render.children)[0], 'viewports')

    def test_the_healths_begin_their_tabs(self) -> None:
        setup = Settings().setup
        self.assertEqual(list(setup.camera.children)[0], 'camera_health')
        self.assertEqual(list(setup.perception.children)[0], 'perception_health')

    def test_the_tabs_in_the_data_s_order(self) -> None:
        self.assertEqual(list(Settings().setup.children),
                         ['camera', 'perception', 'pose', 'flow', 'render', 'sequencer', 'panel', 'inout'])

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
