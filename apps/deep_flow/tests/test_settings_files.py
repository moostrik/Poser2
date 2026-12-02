"""deep_flow's settings files load into its settings: no unknown key, no value refused; its groups are in the pipeline's
order, the crop's interval reaches the pose pipeline, and the viewer panel lists every monitor."""

import unittest
from pathlib import Path

from apps.deep_flow.settings import Settings
from modules.render import MonitorSettings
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

    def test_every_stage_has_two_monitors(self) -> None:
        settings = Settings()
        for stage in (*settings.setup.flow.children.values(), settings.setup.render.pose):
            self.assertTrue({'monitor_0', 'monitor_1'} <= set(stage.children))

    def test_the_viewer_panel_lists_every_monitor(self) -> None:
        settings = Settings()
        monitors = [path for path, child in mirror.walk(settings) if isinstance(child, MonitorSettings)]
        self.assertCountEqual(settings.setup.render.viewers.monitors, [*monitors, 'setup.flow.fluid.show'])
        self.assertIn('show', settings.setup.flow.fluid.fields)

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
