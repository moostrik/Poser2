"""The settings store: a settings file of the whole tree, the default file, names, bad files, and the presets of the
groups that take them."""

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
    flow: Group[Flow] = Group(Flow, share=[input_fps])


class Root(BaseSettings):
    version: Field[int] = Field(1)
    setup: Group[Setup] = Group(Setup)


class Rig(BaseSettings):
    """Two groups of one class with presets, and a flow with presets and a motion inside with presets of its own."""
    input_fps: Field[float] = Field(30.0, access=Field.INIT)
    near: Group[Motion] = Group(Motion, presets=True)
    far: Group[Motion] = Group(Motion, presets=True)
    flow: Group[Flow] = Group(Flow, share=[input_fps], presets=True)


class StoreTest(unittest.TestCase):

    def setUp(self) -> None:
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'settings'
        self.store = SettingsStore(self.folder)

    def read(self, name: str) -> dict:
        return json.loads(self.store.path(name).read_text(encoding='utf-8'))


class TestFiles(StoreTest):

    def test_a_file_holds_the_whole_tree_and_sits_in_the_folder(self) -> None:
        root = Root(version=2)
        root.setup.input_fps = 60.0
        root.setup.camera.exposure = 3000
        root.setup.flow.motion.gain = 2.0
        self.store.save(root, 'studio')
        self.assertEqual(self.store.path('studio'), self.folder / 'studio.json')
        data = self.read('studio')
        self.assertEqual(list(data), ['version', 'setup'])
        self.assertEqual(data['setup']['input_fps'], 60.0)
        self.assertEqual(data['setup']['camera']['exposure'], 3000)
        self.assertNotIn('fps', data['setup']['camera'])        # shared down: its parent's
        self.assertEqual(data['setup']['flow'], {'motion': {'gain': 2.0}})

    def test_a_file_round_trips(self) -> None:
        root = Root()
        root.setup.input_fps = 60.0
        root.setup.camera.exposure = 3000
        root.setup.flow.motion.gain = 2.0
        self.store.save(root, 'studio')
        other = Root()
        self.assertTrue(self.store.load(other, 'studio'))
        self.assertEqual(other.to_dict(), root.to_dict())
        self.assertEqual(other.setup.flow.motion.fps, 60.0)      # the setup's field shared into the flow

    def test_loading_fires_callbacks(self) -> None:
        root = Root()
        root.setup.camera.exposure = 5000
        self.store.save(root, 'studio')
        root.setup.camera.exposure = 1000
        seen: list[int] = []
        root.setup.camera.bind(Camera.exposure, seen.append)
        self.store.load(root, 'studio')
        self.assertEqual(seen, [5000])

    def test_a_save_replaces_the_file_and_leaves_no_temporary_one(self) -> None:
        root = Root()
        root.setup.camera.exposure = 4242
        self.store.save(root, 'studio')
        root.setup.camera.exposure = 9999
        self.store.save(root, 'studio')
        self.assertEqual(self.read('studio')['setup']['camera']['exposure'], 9999)
        self.assertEqual([p.name for p in self.folder.iterdir()], ['studio.json'])

    def test_a_missing_or_unreadable_file_loads_nothing(self) -> None:
        root = Root()
        with self.assertLogs('modules.settings.store', 'WARNING'):
            self.assertFalse(self.store.load(root, 'missing'))
        self.folder.mkdir(parents=True)
        self.store.path('bad').write_text('{corrupt json!!', encoding='utf-8')
        self.store.path('list').write_text('[1, 2]', encoding='utf-8')
        for name in ('bad', 'list'):
            with self.subTest(name=name), self.assertLogs('modules.settings.store', 'WARNING'):
                self.assertFalse(self.store.load(root, name))
        self.assertEqual(root.to_dict(), Root().to_dict())

    def test_scan_lists_the_names_sorted(self) -> None:
        root = Root()
        for name in ('beta', 'alpha'):
            self.store.save(root, name)
        (self.folder / '.hidden.json').write_text('{}', encoding='utf-8')
        self.store.set_default('alpha')
        self.assertEqual(self.store.scan(), ['alpha', 'beta'])

    def test_delete(self) -> None:
        self.store.save(Root(), 'calm')
        self.store.delete('calm')
        self.assertEqual(self.store.scan(), [])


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
            self.store.save(Root(), '../out')


class TestDefault(StoreTest):

    def test_the_default_is_the_fallback_name_until_one_is_set(self) -> None:
        self.assertEqual(self.store.default(), 'studio')
        self.store.set_default('calm')
        self.assertEqual(self.store.default(), 'calm')
        self.assertEqual(SettingsStore(self.folder.parent / 'other', 'Smile').default(), 'Smile')

    def test_set_default_rejects_an_unsafe_name(self) -> None:
        with self.assertRaises(ValueError):
            self.store.set_default('../etc/passwd')

    def test_load_default_file_loads_the_default(self) -> None:
        root = Root()
        root.setup.input_fps = 60.0
        root.setup.flow.motion.gain = 2.0
        self.store.save(root, 'calm')
        self.store.set_default('calm')
        other = Root()
        self.store.load_default_file(other)
        self.assertEqual(other.to_dict(), root.to_dict())

    def test_without_the_default_file_the_start_goes_on_from_the_defaults(self) -> None:
        root = Root()
        with self.assertLogs('modules.settings.store', 'WARNING') as logs:
            self.store.load_default_file(root)
        self.assertTrue(any("start on their defaults" in line for line in logs.output))
        self.assertEqual(root.to_dict(), Root().to_dict())
        self.store.save(root, self.store.default())       # the panel's Save writes the file
        self.assertTrue(self.store.path('studio').exists())


if __name__ == '__main__':
    unittest.main()
