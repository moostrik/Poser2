"""deep_flow's settings files load into its settings: no unknown key, no value refused; its groups are in the pipeline's
order, the crop's interval reaches the pose pipeline, and the viewer panel lists every monitor."""

import unittest
from pathlib import Path

from apps.deep_flow.settings import Settings
from modules.render import MonitorSettings
from modules.settings import SettingsStore, mirror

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

    def test_the_crop_s_interval_reaches_the_pose_pipeline(self) -> None:
        setup = Settings().setup
        setup.perception.pose_crop.interval = 2
        self.assertEqual((setup.crop_interval, setup.pose.pose_pipeline.interval), (2, 2))

    def test_every_stage_has_two_monitors(self) -> None:
        settings = Settings()
        for stage in (*settings.flow.children.values(), settings.setup.render.pose):
            self.assertTrue({'monitor_0', 'monitor_1'} <= set(stage.children))

    def test_the_viewer_panel_lists_every_monitor(self) -> None:
        settings = Settings()
        monitors = [path for path, child in mirror.walk(settings) if isinstance(child, MonitorSettings)]
        self.assertCountEqual(settings.setup.render.viewers.monitors, [*monitors, 'flow.fluid.show'])
        self.assertIn('show', settings.flow.fluid.fields)


if __name__ == '__main__':
    unittest.main()
