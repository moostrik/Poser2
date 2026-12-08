"""The panel's tabs: the children of the setup, a tab with files among them; the mirror keeps which have files and which take presets."""

import unittest

from modules.settings import BaseSettings, Field, Group, SettingsStore, mirror

from ..page import TabEntry, tab_entries


class Camera(BaseSettings):
    exposure: Field[float] = Field(1.0)


class Pose(BaseSettings):
    frequency: Field[float] = Field(30.0)


class Hidden(BaseSettings):
    port: Field[int] = Field(666, visible=False)


class View(BaseSettings):
    width: Field[int] = Field(448)


class Flow(BaseSettings):
    view: Group[View] = Group(View)


class Setup(BaseSettings):
    camera: Group[Camera] = Group(Camera)
    pose: Group[Pose] = Group(Pose)
    flow: Group[Flow] = Group(Flow, files=True, presets=True)
    panel: Group[Hidden] = Group(Hidden)


class Root(BaseSettings):
    setup: Group[Setup] = Group(Setup)


class TestTabs(unittest.TestCase):

    def test_a_tab_per_child_of_the_setup_with_visible_content(self):
        root = Root()
        self.assertEqual(tab_entries(root), [
            TabEntry("setup.camera", root.setup.camera),
            TabEntry("setup.pose", root.setup.pose),
            TabEntry("setup.flow", root.setup.flow),
        ])

    def test_the_mirror_keeps_the_tabs_and_which_have_files(self):
        copy = mirror.build_mirror(mirror.describe(Root()))
        self.assertEqual([entry.path for entry in tab_entries(copy)], ["setup.camera", "setup.pose", "setup.flow"])
        self.assertEqual(SettingsStore.parts(copy), ["setup", "flow"])

    def test_the_mirror_keeps_which_groups_take_presets(self):
        copy = mirror.build_mirror(mirror.describe(Root()))
        self.assertEqual([path for path in ("setup", "setup.camera", "setup.flow", "setup.flow.view", "setup.gone")
                          if SettingsStore.takes_presets(copy, path)], ["setup.flow"])


if __name__ == "__main__":
    unittest.main()
