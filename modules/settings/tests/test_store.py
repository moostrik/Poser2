"""The settings store: the setup and each tab with files saved and loaded on their own, the default files, names and
bad files."""

import json
import tempfile
import unittest
from pathlib import Path

from modules.settings import BaseSettings, Field, Group, SettingsStore


class Camera(BaseSettings):
    exposure: Field[int] = Field(1000)
    resolution: Field[int] = Field(1080, access=Field.INIT)
    fps: Field[float] = Field(30.0, access=Field.INIT)


class Motion(BaseSettings):
    gain: Field[float] = Field(1.0)
    fps: Field[float] = Field(30.0, access=Field.INIT)


class Flow(BaseSettings):
    input_fps: Field[float] = Field(30.0, access=Field.INIT)
    motion: Group[Motion] = Group(Motion, share=[input_fps.as_('fps')])


class Setup(BaseSettings):
    num_cams: Field[int] = Field(1)
    input_fps: Field[float] = Field(30.0, access=Field.INIT)
    camera: Group[Camera] = Group(Camera, share=[input_fps.as_('fps')])
    flow: Group[Flow] = Group(Flow, share=[input_fps], files=True)


class Root(BaseSettings):
    version: Field[int] = Field(1)
    setup: Group[Setup] = Group(Setup)


class Rig(BaseSettings):
    """Two groups of one class with presets, and a flow with presets and a motion inside with presets of its own."""
    input_fps: Field[float] = Field(30.0, access=Field.INIT)
    near: Group[Motion] = Group(Motion, presets=True)
    far: Group[Motion] = Group(Motion, presets=True)
    flow: Group[Flow] = Group(Flow, share=[input_fps], presets=True)


class Deep(BaseSettings):
    flow: Group[Flow] = Group(Flow, files=True)


class WrongSetup(BaseSettings):
    camera: Group[Deep] = Group(Deep)


class Nested(BaseSettings):
    """`files` below a tab."""
    setup: Group[WrongSetup] = Group(WrongSetup)


class Beside(BaseSettings):
    """`files` beside the setup."""
    setup: Group[Setup] = Group(Setup)
    flow: Group[Flow] = Group(Flow, files=True)


class StoreTest(unittest.TestCase):

    def setUp(self) -> None:
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'settings'
        self.store = SettingsStore(self.folder)

    def read(self, group: str, name: str) -> dict:
        return json.loads(self.store.path(group, name).read_text(encoding='utf-8'))


class TestFiles(StoreTest):

    def test_the_tabs_with_files(self) -> None:
        self.assertEqual(SettingsStore.tabs(Root()), ['flow'])
        self.assertEqual(SettingsStore.parts(Root()), ['setup', 'flow'])

    def test_the_setup_file_holds_the_root_without_the_tabs_with_files(self) -> None:
        root = Root(version=2)
        root.setup.input_fps = 60.0
        root.setup.camera.exposure = 3000
        self.store.save(root, 'setup', 'studio')
        data = self.read('setup', 'studio')
        self.assertEqual(list(data), ['version', 'setup'])
        self.assertEqual(data['setup']['input_fps'], 60.0)
        self.assertEqual(data['setup']['camera']['exposure'], 3000)
        self.assertNotIn('fps', data['setup']['camera'])        # shared down: its parent's
        self.assertNotIn('flow', data['setup'])

    def test_a_tabs_file_holds_that_tab(self) -> None:
        root = Root()
        root.setup.flow.motion.gain = 2.0
        self.store.save(root, 'flow', 'calm')
        self.assertEqual(self.read('flow', 'calm'), {'motion': {'gain': 2.0}})

    def test_each_part_round_trips(self) -> None:
        root = Root()
        root.setup.input_fps = 60.0
        root.setup.camera.exposure = 3000
        root.setup.flow.motion.gain = 2.0
        self.store.save(root, 'setup', 'studio')
        self.store.save(root, 'flow', 'calm')
        other = Root()
        self.assertTrue(self.store.load(other, 'setup', 'studio'))
        self.assertTrue(self.store.load(other, 'flow', 'calm'))
        self.assertEqual(other.to_dict(), root.to_dict())
        self.assertEqual(other.setup.flow.motion.fps, 60.0)      # the setup's field shared into the flow

    def test_loading_one_part_leaves_the_other_as_it_was(self) -> None:
        root = Root()
        root.setup.flow.motion.gain = 2.0
        self.store.save(root, 'flow', 'calm')
        other = Root()
        other.setup.input_fps = 50.0
        other.setup.camera.exposure = 4000
        other.setup.num_cams = 2
        before = other.to_dict()
        self.store.load(other, 'flow', 'calm')
        after = other.to_dict()
        self.assertEqual(after['setup'].pop('flow'), {'motion': {'gain': 2.0}})
        before['setup'].pop('flow')
        self.assertEqual(after, before)
        self.assertEqual(other.setup.flow.motion.fps, 50.0)      # a tab's file holds no shared field
        other.setup.flow.motion.gain = 3.0
        self.store.save(root, 'setup', 'studio')
        self.store.load(other, 'setup', 'studio')
        self.assertEqual(other.setup.flow.motion.gain, 3.0)      # nor does the setup's file hold the tab

    def test_loading_fires_callbacks(self) -> None:
        root = Root()
        root.setup.camera.exposure = 5000
        self.store.save(root, 'setup', 'studio')
        root.setup.camera.exposure = 1000
        seen: list[int] = []
        root.setup.camera.bind(Camera.exposure, seen.append)
        self.store.load(root, 'setup', 'studio')
        self.assertEqual(seen, [5000])

    def test_a_save_replaces_the_file_and_leaves_no_temporary_one(self) -> None:
        root = Root()
        root.setup.camera.exposure = 4242
        self.store.save(root, 'setup', 'studio')
        root.setup.camera.exposure = 9999
        self.store.save(root, 'setup', 'studio')
        self.assertEqual(self.read('setup', 'studio')['setup']['camera']['exposure'], 9999)
        self.assertEqual([p.name for p in (self.folder / 'setup').iterdir()], ['studio.json'])

    def test_a_missing_or_unreadable_file_loads_nothing(self) -> None:
        root = Root()
        with self.assertLogs('modules.settings.store', 'WARNING'):
            self.assertFalse(self.store.load(root, 'flow', 'missing'))
        path = self.store.path('flow', 'bad')
        path.parent.mkdir(parents=True)
        path.write_text('{corrupt json!!', encoding='utf-8')
        with self.assertLogs('modules.settings.store', 'WARNING'):
            self.assertFalse(self.store.load(root, 'flow', 'bad'))
        self.store.path('flow', 'list').write_text('[1, 2]', encoding='utf-8')
        self.store.path('setup', 'list').parent.mkdir(parents=True)
        self.store.path('setup', 'list').write_text('[1, 2]', encoding='utf-8')
        for group in ('flow', 'setup'):
            with self.subTest(group=group), self.assertLogs('modules.settings.store', 'WARNING'):
                self.assertFalse(self.store.load(root, group, 'list'))
        self.assertEqual(root.to_dict(), Root().to_dict())

    def test_scan_lists_a_root_groups_names_sorted(self) -> None:
        root = Root()
        for name in ('beta', 'alpha'):
            self.store.save(root, 'flow', name)
        self.store.save(root, 'setup', 'studio')
        (self.folder / 'flow' / '.hidden.json').write_text('{}', encoding='utf-8')
        self.assertEqual(self.store.scan('flow'), ['alpha', 'beta'])
        self.assertEqual(self.store.scan('setup'), ['studio'])
        self.assertEqual(self.store.scan('other'), [])

    def test_delete(self) -> None:
        self.store.save(Root(), 'flow', 'calm')
        self.store.delete('flow', 'calm')
        self.assertEqual(self.store.scan('flow'), [])


class TestPresets(StoreTest):

    def read_preset(self, cls: str, name: str) -> dict:
        return json.loads(self.store.preset_path(cls, name).read_text(encoding='utf-8'))

    def test_a_preset_sits_beside_the_settings_folder_under_its_class(self) -> None:
        rig = Rig()
        rig.near.gain = 2.0
        self.store.save_preset(rig, 'near', 'calm')
        self.assertEqual(self.store.preset_path('Motion', 'calm'), self.folder.parent / 'presets' / 'Motion' / 'calm.json')
        self.assertEqual(self.read_preset('Motion', 'calm'), {'gain': 2.0, 'fps': 30.0})

    def test_a_preset_loads_into_any_group_of_its_class_and_only_there(self) -> None:
        rig = Rig()
        rig.near.gain = 2.0
        self.store.save_preset(rig, 'near', 'calm')
        other = Rig()
        before = other.to_dict()
        self.assertTrue(self.store.load_preset(other, 'far', 'calm'))
        self.assertEqual(other.far.gain, 2.0)
        after = other.to_dict()
        after.pop('far')
        before.pop('far')
        self.assertEqual(after, before)

    def test_a_value_shared_in_from_outside_the_group_is_left_out(self) -> None:
        rig = Rig(input_fps=60.0)
        rig.flow.motion.gain = 2.0
        self.store.save_preset(rig, 'flow', 'fast')
        self.assertEqual(self.read_preset('Flow', 'fast'), {'motion': {'gain': 2.0}})
        self.store.save_preset(rig, 'flow.motion', 'fast')
        self.assertEqual(self.read_preset('Motion', 'fast'), {'gain': 2.0})

    def test_presets_nest(self) -> None:
        rig = Rig()
        rig.flow.motion.gain = 2.0
        self.store.save_preset(rig, 'flow', 'outer')
        rig.flow.motion.gain = 3.0
        self.store.save_preset(rig, 'flow.motion', 'inner')
        other = Rig()
        self.store.load_preset(other, 'flow', 'outer')
        self.assertEqual(other.flow.motion.gain, 2.0)
        self.store.load_preset(other, 'flow.motion', 'inner')
        self.assertEqual(other.flow.motion.gain, 3.0)

    def test_an_older_shape_loads_what_it_holds_and_keeps_the_rest(self) -> None:
        path = self.store.preset_path('Motion', 'old')
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'gain': 2.0, 'gone': 1}), encoding='utf-8')
        rig = Rig()
        rig.near.fps = 50.0
        with self.assertLogs('modules.settings', 'WARNING'):
            self.assertTrue(self.store.load_preset(rig, 'near', 'old'))
        self.assertEqual((rig.near.gain, rig.near.fps), (2.0, 50.0))

    def test_list_delete_and_a_missing_preset(self) -> None:
        rig = Rig()
        for name in ('beta', 'alpha'):
            self.store.save_preset(rig, 'near', name)
        self.assertEqual(self.store.presets('Motion'), ['alpha', 'beta'])
        self.assertEqual(self.store.presets('Flow'), [])
        self.store.delete_preset('Motion', 'beta')
        self.assertEqual(self.store.presets('Motion'), ['alpha'])
        with self.assertLogs('modules.settings.store', 'WARNING'):
            self.assertFalse(self.store.load_preset(rig, 'near', 'beta'))
        with self.assertRaises(ValueError):
            self.store.save_preset(rig, 'near', '../out')


class TestNames(StoreTest):

    def test_a_safe_name_passes(self) -> None:
        for name in ('studio', 'very nice', 'take-1', 'Smile'):
            self.store.validate_name(name)

    def test_an_unsafe_name_raises(self) -> None:
        for name in ('', 'foo/bar', 'foo\\bar', '.hidden', '../etc/passwd'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.store.validate_name(name)

    def test_a_save_under_an_unsafe_name_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.store.save(Root(), 'flow', '../out')


class TestDefault(StoreTest):

    def test_each_root_group_starts_on_the_default_name_until_one_is_set(self) -> None:
        self.assertEqual(self.store.default('setup'), 'studio')
        self.store.set_default('flow', 'calm')
        self.assertEqual(self.store.default('flow'), 'calm')
        self.assertEqual(self.store.default('setup'), 'studio')
        self.assertEqual(SettingsStore(self.folder, 'Smile').default('setup'), 'Smile')

    def test_set_default_rejects_an_unsafe_name(self) -> None:
        with self.assertRaises(ValueError):
            self.store.set_default('flow', '../etc/passwd')

    def test_load_default_files_loads_the_setup_then_the_tabs(self) -> None:
        root = Root()
        root.setup.input_fps = 60.0
        root.setup.camera.exposure = 3000
        root.setup.flow.motion.gain = 2.0
        self.store.save(root, 'setup', 'studio')
        self.store.save(root, 'flow', 'calm')
        self.store.set_default('flow', 'calm')
        other = Root()
        self.store.load_default_files(other)
        self.assertEqual(other.to_dict(), root.to_dict())

    def test_without_the_setup_file_the_start_goes_on_from_the_defaults(self) -> None:
        root = Root()
        with self.assertLogs('modules.settings.store', 'WARNING') as logs:
            self.store.load_default_files(root)
        self.assertTrue(any("setup starts on its defaults" in line for line in logs.output))
        self.assertEqual(root.to_dict(), Root().to_dict())
        self.store.save(root, 'setup', self.store.default('setup'))       # the panel's Save writes the file
        self.assertTrue(self.store.path('setup', 'studio').exists())

    def test_without_a_tabs_file_its_defaults_stay(self) -> None:
        root = Root()
        root.setup.camera.exposure = 3000
        self.store.save(root, 'setup', 'studio')
        other = Root()
        with self.assertLogs('modules.settings.store', 'WARNING'):
            self.store.load_default_files(other)
        self.assertEqual(other.setup.camera.exposure, 3000)
        self.assertEqual(other.setup.flow.motion.gain, 1.0)

    def test_files_on_a_group_that_is_no_child_of_the_setup_is_refused(self) -> None:
        for tree in (Nested(), Beside()):
            with self.subTest(tree=type(tree).__name__), self.assertRaises(ValueError):
                self.store.load_default_files(tree)


if __name__ == '__main__':
    unittest.main()
