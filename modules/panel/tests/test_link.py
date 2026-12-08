"""The link: the app's end (PanelServer) and the panel's (AppLink) over a pipe, without a process or NiceGUI."""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from enum import IntEnum
from multiprocessing import Pipe
from typing import Callable

from modules.utils import DropWarning, LogRingBuffer, Verdict
from modules.settings import BaseSettings, Field, Group, GroupList, ListOp, SettingsList, SettingsStore, Widget, mirror

from ..process import AppLink
from ..server import PanelServer, PanelSettings


class Flow(BaseSettings):
    gain = Field(1.0)


class Probe(BaseSettings):
    rate = Field(30.0)
    fps = Field(0.0, access=Field.DISPLAY)
    reset = Field(False, widget=Widget.button)
    flow = Group(Flow, files=True, presets=True)


class Root(BaseSettings):
    setup = Group(Probe)


def until(condition: Callable[[], bool], timeout: float = 2.0) -> bool:
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


class Panelled(BaseSettings):
    panel = Group(PanelSettings)


class TestDrops(unittest.TestCase):
    """The drops of all stages and their verdict, over the link into the mirror."""

    def setUp(self):
        DropWarning.clear()
        self.addCleanup(DropWarning.clear)
        self.tree = Panelled()
        self.tree.initialize()
        app_end, panel_end = Pipe()
        self.server = PanelServer(self.tree, self.tree.panel, SettingsStore(self.enterContext(tempfile.TemporaryDirectory())), "Test")
        self.server._conn = app_end
        self.thread = threading.Thread(target=self.server._link, args=(app_end,), daemon=True)
        self.thread.start()
        _, description, values, _, _ = panel_end.recv()
        self.copy = mirror.build_mirror(description)
        mirror.apply(self.copy, values)
        self.panel = self.copy.children["panel"]
        self.end = panel_end

    def tearDown(self):
        self.server._stopped.set()
        self.thread.join(timeout=2.0)
        self.end.close()

    def shown(self, dropped: int, drops: Verdict) -> bool:
        end = time.perf_counter() + 2.0
        while (self.panel.dropped, self.panel.drops.name) != (dropped, drops.name) and time.perf_counter() < end:
            if self.end.poll(0.1):
                message = self.end.recv()
                if message[0] == "values":
                    mirror.apply(self.copy, message[1])
        return (self.panel.dropped, self.panel.drops.name) == (dropped, drops.name)

    def test_before_the_first_picture_they_are_counted_and_not_judged(self):
        DropWarning("Camera 0").add(4)
        self.assertTrue(self.shown(4, Verdict.GREY))

    def test_the_drops_of_all_stages_are_one_count_and_its_verdict(self):
        DropWarning.set_first_picture(time.perf_counter() - 20.0)
        self.assertTrue(self.shown(0, Verdict.GREEN))
        DropWarning("Perception").add(2)
        DropWarning("Camera 1").add(3)
        self.assertTrue(self.shown(5, Verdict.AMBER))


class TestLink(unittest.TestCase):
    def setUp(self):
        self.tree = Root()
        self.tree.initialize()
        self.presses: list[bool] = []
        self.tree.setup.bind(Probe.reset, self.presses.append)
        self.store = SettingsStore(Path(self.enterContext(tempfile.TemporaryDirectory())) / "settings")

        app_end, panel_end = Pipe()
        self.server = PanelServer(self.tree, PanelSettings(), self.store, "Test")
        self.server._conn = app_end
        self.thread = threading.Thread(target=self.server._link, args=(app_end,), daemon=True)
        self.thread.start()

        _, description, values, _, _ = panel_end.recv()
        self.copy = mirror.build_mirror(description)
        mirror.apply(self.copy, values)
        self.ended = threading.Event()
        self.link = AppLink(panel_end, LogRingBuffer(), on_loop=lambda call, *args: call(*args), on_end=self.ended.set)
        self.link.watch(self.copy)
        threading.Thread(target=self.link.receive, daemon=True).start()

    def tearDown(self):
        with self.assertLogs("modules.panel.server", level="INFO"):
            self.server.stop()
        self.thread.join(timeout=2.0)
        self.link.close()

    def test_a_mirror_write_reaches_the_tree_and_does_not_come_back(self):
        seen: list[float] = []
        setup = self.copy.children["setup"]
        setup.bind(setup.fields["rate"], seen.append)
        for rate in (1.0, 2.0, 3.0):        # a slider dragged
            setup.rate = rate
        self.assertTrue(until(lambda: self.tree.setup.rate == 3.0))
        time.sleep(0.3)                     # three of the link's sends
        self.assertEqual(seen, [1.0, 2.0, 3.0])

    def test_a_tree_change_reaches_the_mirror(self):
        self.tree.setup.fps = 59.5
        self.assertTrue(until(lambda: self.copy.children["setup"].fps == 59.5))

    def test_a_press_fires_the_action(self):
        setup = self.copy.children["setup"]
        setup.fields["reset"].fire(setup)
        self.assertTrue(until(lambda: self.presses == [True]))

    def test_a_refused_write_goes_back(self):
        setup = self.copy.children["setup"]
        self.link._from_app = True          # the mirror holds a value without sending it
        setup.rate = 99.0
        self.link._from_app = False
        with self.assertLogs("modules.panel.server", level="WARNING"):
            self.link.send(("set", "setup", "rate", "fast"))
            self.assertTrue(until(lambda: setup.rate == 30.0))
        self.assertEqual(self.tree.setup.rate, 30.0)

    def test_the_setup_and_a_tab_with_files_are_saved_and_loaded_over_the_link(self):
        self.tree.setup.rate = 10.0
        self.tree.setup.flow.gain = 2.0
        self.assertTrue(self.link.save("setup", "studio"))
        self.assertTrue(self.link.save("flow", "calm"))
        self.assertEqual(self.store.scan("setup"), ["studio"])
        self.assertEqual(self.store.scan("flow"), ["calm"])
        self.tree.setup.rate = 20.0
        self.tree.setup.flow.gain = 3.0
        self.assertTrue(self.link.load("flow", "calm"))
        self.assertEqual((self.tree.setup.rate, self.tree.setup.flow.gain), (20.0, 2.0))     # the setup as it was
        self.tree.setup.flow.gain = 4.0
        self.assertTrue(self.link.load("setup", "studio"))
        self.assertEqual((self.tree.setup.rate, self.tree.setup.flow.gain), (10.0, 4.0))     # the tab as it was

    def test_a_group_s_preset_is_saved_and_loaded_over_the_link(self):
        self.tree.setup.rate = 10.0
        self.tree.setup.flow.gain = 2.0
        self.assertTrue(self.link.save_preset("setup.flow", "calm"))
        self.assertEqual(self.store.presets("Flow"), ["calm"])
        self.tree.setup.rate = 20.0
        self.tree.setup.flow.gain = 3.0
        self.assertTrue(self.link.load_preset("setup.flow", "calm"))
        self.assertEqual((self.tree.setup.rate, self.tree.setup.flow.gain), (20.0, 2.0))     # the group alone

    def test_a_preset_of_a_group_without_presets_is_refused(self):
        with self.assertLogs("modules.panel.server", level="WARNING"):
            self.assertFalse(self.link.save_preset("setup", "calm"))
        with self.assertLogs("modules.panel.server", level="WARNING"):
            self.assertFalse(self.link.load_preset("setup.flow", ".hidden"))
        self.assertEqual(self.store.presets("Probe"), [])

    def test_a_bad_request_is_refused(self):
        with self.assertLogs("modules.panel.server", level="WARNING"):
            self.assertFalse(self.link.load("setup", ".hidden"))     # an invalid name: refused without a file
        with self.assertLogs("modules.panel.server", level="WARNING"):
            self.assertFalse(self.link.save("camera", "studio"))      # no part of that name

    def test_stop_ends_the_panel(self):
        self.server._stopped.set()
        self.server._send(("stop",))
        self.assertTrue(self.ended.wait(2.0))


class Shape(IntEnum):
    LINE = 0
    DOT = 1


class Line(BaseSettings):
    width = Field(1.0)


class Dot(BaseSettings):
    radius = Field(2.0)


class Shapes(BaseSettings):
    layers = GroupList({Shape.LINE: Line, Shape.DOT: Dot}, default=[Shape.LINE])


class ShapeRoot(BaseSettings):
    setup = Group(Shapes)


class TestListLink(unittest.TestCase):
    """A group list's add, remove and move from the panel, and a load's replace from the app."""

    def setUp(self):
        self.tree = ShapeRoot()
        self.tree.initialize()
        self.store = SettingsStore(Path(self.enterContext(tempfile.TemporaryDirectory())) / "settings")
        app_end, panel_end = Pipe()
        self.server = PanelServer(self.tree, PanelSettings(), self.store, "Test")
        self.server._conn = app_end
        self.thread = threading.Thread(target=self.server._link, args=(app_end,), daemon=True)
        self.thread.start()
        _, description, values, _, _ = panel_end.recv()
        self.copy = mirror.build_mirror(description)
        mirror.apply(self.copy, values)
        self.link = AppLink(panel_end, LogRingBuffer(), on_loop=lambda call, *args: call(*args), on_end=lambda: None)
        self.link.watch(self.copy)
        threading.Thread(target=self.link.receive, daemon=True).start()
        mirrored = mirror.find(self.copy, "setup.layers")
        assert isinstance(mirrored, SettingsList)
        self.mirrored: SettingsList = mirrored
        self.layers: SettingsList = self.tree.setup.layers

    def tearDown(self):
        with self.assertLogs("modules.panel.server", level="INFO"):
            self.server.stop()
        self.thread.join(timeout=2.0)
        self.link.close()

    def test_the_mirror_starts_with_the_trees_children(self):
        self.assertEqual(self.mirrored.ids(), self.layers.ids())

    def test_an_add_reaches_the_tree_with_its_values_and_does_not_come_back(self):
        changes: list = []
        self.mirrored.on_change.add_callback(changes.append)
        child_id = self.mirrored.add("DOT", 0)
        self.assertTrue(until(lambda: self.layers.ids()[:1] == [child_id]))
        dot = self.mirrored.children[child_id]
        dot.radius = 5.0                    # its fields are bound
        self.assertTrue(until(lambda: getattr(self.layers.children[child_id], "radius") == 5.0))
        time.sleep(0.3)                     # three of the link's sends
        self.assertEqual([c.op for c in changes], [ListOp.ADD])

    def test_a_child_moved_into_another_place_keeps_its_values(self):
        line_id = self.mirrored.ids()[0]
        self.mirrored.children[line_id].width = 3.0
        self.mirrored.add("DOT")
        child = self.mirrored.remove(line_id)
        self.mirrored.insert(line_id, "LINE", child, 1)
        self.assertTrue(until(lambda: self.layers.ids() == self.mirrored.ids()))
        self.assertEqual(getattr(self.layers.children[line_id], "width"), 3.0)

    def test_a_move_and_a_remove_reach_the_tree(self):
        dot_id = self.mirrored.add("DOT")
        self.mirrored.move(dot_id, 0)
        self.assertTrue(until(lambda: self.layers.ids()[:1] == [dot_id]))
        self.mirrored.remove(dot_id)
        self.assertTrue(until(lambda: dot_id not in self.layers.ids()))

    def test_a_load_replaces_the_mirrors_children(self):
        self.tree.update_from_dict({"setup": {"layers": [{"id": "a", "kind": "DOT", "radius": 4.0}]}})
        self.assertTrue(until(lambda: self.mirrored.ids() == ["a"]))
        self.assertTrue(until(lambda: getattr(self.mirrored.children["a"], "radius") == 4.0))

    def test_a_refused_add_goes_back(self):
        self.link._from_app = True          # the mirror holds a child without sending it
        extra = self.mirrored.add("DOT")
        self.link._from_app = False
        with self.assertLogs("modules.panel.server", level="WARNING"):
            self.link.send(("add", "setup.layers", 0, self.layers.ids()[0], "DOT", {}))     # an id it holds
            self.assertTrue(until(lambda: extra not in self.mirrored.ids()))
        self.assertEqual(self.mirrored.ids(), self.layers.ids())

if __name__ == "__main__":
    unittest.main()
