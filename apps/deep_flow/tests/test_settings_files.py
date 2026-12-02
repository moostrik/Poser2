"""deep_flow's settings files load into its settings: no unknown key, no value refused; its groups are in the pipeline's
order, every monitor has its settings in the render, and no flow stage holds one."""

import unittest
from pathlib import Path

from apps.deep_flow.settings import Monitor, Settings
from modules.settings import BaseSettings, Field, Group, SettingsStore, mirror

STORE: SettingsStore = SettingsStore(Path(__file__).resolve().parents[1] / 'data' / 'settings')


class SettingsFilesTest(unittest.TestCase):
    def test_every_file_loads(self) -> None:
        for group in ('setup', 'flow'):
            names: list[str] = STORE.scan(group)
            self.assertTrue(names)
            for name in names:
                with self.subTest(group=group, name=name), self.assertNoLogs('modules.settings', level='WARNING'):
                    settings = Settings()
                    self.assertTrue(STORE.load(settings, group, name))

    def test_the_perception_s_groups_are_in_the_pipeline_s_order(self) -> None:
        self.assertEqual(list(Settings().setup.perception.children),
                         ['person_detector', 'tracker', 'pose_crop', 'pose', 'perception_frame_join'])

    def test_every_monitor_but_the_show_has_its_settings_in_the_render(self) -> None:
        monitors = Settings().setup.render.monitors
        self.assertEqual(list(monitors.children), [name.name.lower() for name in Monitor if name != Monitor.SHOW])

    def test_no_flow_stage_holds_a_monitor_or_the_show(self) -> None:
        for path, stage in mirror.walk(Settings().setup.flow):
            with self.subTest(path=path):
                self.assertFalse([name for name in stage.children if name.startswith('monitor_')])
                self.assertNotIn('show', stage.fields)

    def test_the_pinned_readouts(self) -> None:
        def pinned(settings: BaseSettings) -> list[str]:
            names = [field.label or name for name, field in settings.fields.items() if field.pinned is not None and field.access == Field.READ]
            for name, child in settings.children.items():
                group = getattr(type(settings), name, None)
                names += pinned(child) if not isinstance(group, Group) or group.pinned else []
            return names
        self.assertCountEqual(pinned(Settings()), ['camera', 'drops', 'output', 'RGB-D', 'Poses'])


if __name__ == '__main__':
    unittest.main()
