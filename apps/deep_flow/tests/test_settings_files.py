"""deep_flow's settings files and presets load into its settings: no unknown key, no value refused, every value kept; its groups are in the pipeline's
order, every kind of monitor has its settings, and no flow stage holds one."""

import json
import unittest
from pathlib import Path
from typing import Any

from apps.deep_flow.settings import MONITORS, Monitor, Settings
from modules.settings import BaseSettings, Field, Group, SettingsStore, mirror

STORE: SettingsStore = SettingsStore(Path(__file__).resolve().parents[1] / 'data' / 'settings')
MISSING: object = object()
PRESET_GROUPS: tuple[str, ...] = ('setup.flow', 'setup.render.viewports')


def leaves(node: dict, at: str = "") -> dict[str, Any]:
    """Each value of a settings dict by its dotted path."""
    found: dict[str, Any] = {}
    for key, value in node.items():
        path = f"{at}.{key}" if at else key
        found |= leaves(value, path) if isinstance(value, dict) else {path: value}
    return found


class SettingsFilesTest(unittest.TestCase):
    def test_every_file_loads(self) -> None:
        names: list[str] = STORE.scan()
        self.assertIn(STORE.default(), names)
        for name in names:
            with self.subTest(name=name), self.assertNoLogs('modules.settings', level='WARNING'):
                self.assertTrue(STORE.load(Settings(), name))

    def test_every_file_keeps_its_values(self) -> None:
        """Each file loaded gives back every key it holds at its value: no value moved to a place the file does not
        hold, so none falls back to its default."""
        for name in STORE.scan():
            with self.subTest(name=name):
                settings = Settings()
                STORE.load(settings, name)
                kept = leaves(settings.to_dict())
                stored = json.loads(STORE.path(name).read_text(encoding='utf-8'))
                self.assertEqual({path: value for path, value in leaves(stored).items() if kept.get(path, MISSING) != value}, {})

    def test_every_preset_loads_into_its_group(self) -> None:
        for path in PRESET_GROUPS:
            settings = Settings()
            names: list[str] = STORE.presets(type(mirror.find(settings, path)).__name__)
            self.assertTrue(names)
            for name in names:
                with self.subTest(path=path, name=name), self.assertNoLogs('modules.settings', level='WARNING'):
                    self.assertTrue(STORE.load_preset(settings, path, name))

    def test_the_perception_s_groups_are_in_the_pipeline_s_order(self) -> None:
        self.assertEqual(list(Settings().setup.perception.children),
                         ['camera_person_detector', 'camera_pose_crop', 'players', 'poses', 'perception_frame_join',
                          'perception_health'])

    def test_the_pose_s_groups_by_stage_each_in_its_run_order(self) -> None:
        pose = Settings().setup.pose
        self.assertEqual([name for name in pose.children if name in ('raw', 'clean', 'smooth', 'lerp')], ['raw', 'clean', 'smooth', 'lerp'])
        self.assertEqual(list(pose.raw.children), ['window'])
        self.assertEqual(list(pose.clean.children), ['confidence_filter', 'velocity_extractor', 'window'])
        self.assertEqual(list(pose.smooth.children), ['point_estimator', 'motion_extractor', 'moving_average', 'window'])
        self.assertEqual(list(pose.lerp.children), ['interpolator', 'spring_follower', 'window'])

    def test_the_viewports_end_the_render(self) -> None:
        setup = Settings().setup
        self.assertNotIn('viewports', setup.children)
        self.assertEqual(list(setup.render.children)[-1], 'viewports')

    def test_every_kind_of_monitor_has_its_settings(self) -> None:
        self.assertEqual(list(MONITORS), list(Monitor))

    def test_no_flow_stage_holds_a_monitor_or_the_final_picture(self) -> None:
        for path, stage in mirror.walk(Settings().setup.flow):
            with self.subTest(path=path):
                self.assertFalse([name for name in stage.children if name.startswith('monitor_')])
                self.assertNotIn('final', stage.fields)

    def test_the_pinned_readouts(self) -> None:
        def pinned(settings: BaseSettings) -> list[str]:
            names = [field.label or name for name, field in settings.fields.items() if field.pinned is not None and field.access == Field.DISPLAY]
            for name, child in settings.children.items():
                group = getattr(type(settings), name, None)
                names += pinned(child) if not isinstance(group, Group) or group.pinned else []
            return names
        self.assertCountEqual(pinned(Settings()), ['camera', 'perception', 'drops', 'output', 'RGB-D', 'Poses'])


if __name__ == '__main__':
    unittest.main()
