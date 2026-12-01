"""The Control base class through a fake subclass, the registry, and the pure helpers."""

import unittest
from enum import Enum
from typing import Any

from modules.settings import BaseSettings, Field, Group, Widget, mirror
from modules.utils import Color, Point2f, Rect

from ..controls import (CONTROLS, Checklist, Control, DropsReadout, Fallback, PinnedReadout, Order, Playlist, SortableList, SwitchList, ViewerStacks, access_css_class,
                        control_class, format_readout, format_time, generate_label)
from ..page import cam_ids


class Mode(Enum):
    A = 1
    B = 2


class Probe(BaseSettings):
    gain = Field(1.0, min=0.0, max=10.0, access=Field.READWRITE)
    level = Field(0.0)
    readout = Field(0.5, access=Field.READ)
    port = Field(80, access=Field.INIT)
    names = Field(["a", "b"])
    modes = Field([Mode.A])


class FakeControl(Control):
    """Records what it was asked to show; builds nothing."""

    def build(self) -> None:
        self.shows: list = []

    def show(self, value) -> None:
        self.shows.append(value)


class TestControl(unittest.TestCase):
    def setUp(self):
        self.probe = Probe()
        self.probe.initialize()

    def test_resolves_label_lock_and_bind(self):
        gain = FakeControl(self.probe, "gain", self.probe.fields["gain"])
        self.assertEqual(gain.label, "Gain")
        self.assertFalse(gain.locked)
        self.assertTrue(gain.bound)        # READWRITE: the app may write it
        self.assertTrue(FakeControl(self.probe, "level", self.probe.fields["level"]).bound)     # WRITE, the default: bound too
        self.assertFalse(FakeControl(self.probe, "port", self.probe.fields["port"]).bound)      # INIT: cannot change
        self.assertEqual(gain.shown, 1.0)
        readout = FakeControl(self.probe, "readout", self.probe.fields["readout"])
        self.assertTrue(readout.locked)
        self.assertTrue(readout.bound)

    def test_commit_writes_and_shows_the_field_value(self):
        gain = FakeControl(self.probe, "gain", self.probe.fields["gain"])
        gain.commit(2)
        self.assertEqual(self.probe.gain, 2.0)
        self.assertEqual(gain.shows, [2.0])
        self.assertEqual(gain.shown, 2.0)

    def test_the_bind_shows_only_what_changed_outside(self):
        gain = FakeControl(self.probe, "gain", self.probe.fields["gain"])
        gain.refresh()
        self.assertEqual(gain.shows, [])
        gain.commit(3.0)                     # the echo guard: a committed value is not pushed back
        gain.refresh()
        self.assertEqual(gain.shows, [3.0])
        self.probe.gain = 4.0
        self.probe.gain = 4.0                # no change, no callback
        gain.refresh()
        self.assertEqual(gain.shows, [3.0, 4.0])

    def test_a_list_value_is_compared_by_content(self):
        names = FakeControl(self.probe, "names", self.probe.fields["names"])
        names.refresh()
        self.assertEqual(names.shows, [])
        self.probe.names = ["a", "b", "c"]
        self.assertEqual(names.shows, [["a", "b", "c"]])


class Part(Enum):
    A = 1
    B = 2
    C = 3


class Lists(BaseSettings):
    parts = Field([Part.C, Part.A])
    all_parts = Field([Part.B, Part.C, Part.A])


class TestSortableList(unittest.TestCase):
    """The order and the active set a list takes from its field, and the value it writes; no row is drawn."""

    def setUp(self):
        self.lists = Lists()
        self.lists.initialize()

    def make(self, base: type[SortableList], name: str = "parts") -> SortableList:
        def build(control: Any) -> None:
            control.members = list(Part)
            control._take(control.shown)

        # A class without `widget` in its own body is not to replace the registered control
        cls = type("Bare", (base,), {"widget": None, "build": build, "_rebuild": lambda control: None})
        return cls(self.lists, name, self.lists.fields[name])

    def test_a_checklist_keeps_the_enum_s_order(self):
        parts = self.make(Checklist)
        self.assertEqual((parts.order, parts.active), ([Part.A, Part.B, Part.C], {Part.A, Part.C}))
        parts._check(Part.B, True)
        self.assertEqual(self.lists.parts, [Part.A, Part.B, Part.C])
        parts._check(Part.A, False)
        self.assertEqual(self.lists.parts, [Part.B, Part.C])
        self.lists.parts = []
        self.assertEqual((parts.order, parts.active), ([Part.A, Part.B, Part.C], set()))

    def test_a_playlist_has_the_active_first_in_their_order(self):
        parts = self.make(Playlist)
        self.assertEqual((parts.order, parts.active), ([Part.C, Part.A, Part.B], {Part.A, Part.C}))
        parts._move(0, 1)
        self.assertEqual(self.lists.parts, [Part.A, Part.C])
        parts._check(Part.A, False)
        self.assertEqual((self.lists.parts, parts.order), ([Part.C], [Part.C, Part.A, Part.B]))

    def test_an_order_holds_every_member(self):
        parts = self.make(Order, "all_parts")
        self.assertEqual((parts.order, parts.active), ([Part.B, Part.C, Part.A], set(Part)))
        parts._move(2, -1)
        self.assertEqual(self.lists.all_parts, [Part.B, Part.A, Part.C])


class Switches(BaseSettings):
    viewers = Field([True, False])


class FakeSwitch:
    def __init__(self, on: bool) -> None:
        self.on: bool = on

    def set_value(self, on: bool) -> None:
        self.on = on


class TestSwitchList(unittest.TestCase):
    """A switch's write and the switches a value shows; no element is drawn."""

    def setUp(self) -> None:
        def rebuild(control: Any, value: list[bool]) -> None:
            control.switches = [FakeSwitch(on) for on in value]

        def build(control: Any) -> None:
            rebuild(control, control.shown)

        self.settings = Switches()
        self.settings.initialize()
        cls: Any = type("Bare", (SwitchList,), {"widget": None, "_rebuild": rebuild, "build": build})
        self.control = cls(self.settings, "viewers", self.settings.fields["viewers"])

    def shown(self) -> list[bool]:
        return [switch.on for switch in self.control.switches]

    def test_a_switch_writes_its_item(self) -> None:
        self.control._commit_item(1, True)
        self.assertEqual(self.settings.viewers, [True, True])

    def test_a_value_of_another_length_rebuilds_the_switches(self) -> None:
        self.settings.viewers = [False, True]
        self.assertEqual(self.shown(), [False, True])
        self.settings.viewers = [True, False, True]
        self.assertEqual(self.shown(), [True, False, True])


class Place(Enum):
    LEFT = 0
    RIGHT = 1


class Count(Enum):
    ONE = 1
    TWO = 2


class StackMonitor(BaseSettings):
    enabled = Field(False)
    viewer = Field(Place.LEFT)
    z = Field(0, min=0)


class Stage(BaseSettings):
    show = Field(True)
    monitor_0 = Group(StackMonitor)
    monitor_1 = Group(StackMonitor)


class Stacks(BaseSettings):
    num_viewers = Field(Count.TWO)
    monitors = Field(["stage.monitor_0", "stage.show", "stage.monitor_1", "other.monitor_0"], access=Field.READ)
    enabled = Field([True, True], widget=Widget.viewer_stacks, options=monitors, count=num_viewers)


class Root(BaseSettings):
    viewers = Group(Stacks)
    stage = Group(Stage)
    other = Group(Stage)


class TestViewerStacks(unittest.TestCase):
    """The monitors each viewer lists and the fields a row writes; no element is drawn."""

    def setUp(self) -> None:
        def build(control: Any) -> None:
            control.layouts = [control.stacks(control.shown)]

        def show(control: Any, value: Any) -> None:
            control.layouts.append(control.stacks(value))

        self.root = Root()
        self.root.initialize()
        cls: Any = type("Bare", (ViewerStacks,), {"widget": None, "build": build, "show": show})
        viewers = self.root.viewers
        self.control = cls(viewers, "enabled", viewers.fields["enabled"], self.root)

    def names(self) -> list[list[str]]:
        return [[self.control.rows[index].label for index in stack] for stack in self.control.layouts[-1]]

    def test_the_show_is_the_lowest_of_viewer_0(self) -> None:
        self.assertEqual(self.names(), [["Other Monitor 0", "Monitor 1", "Stage Monitor 0", "Show"], []])

    def test_the_monitors_that_are_on_come_first_by_their_z(self) -> None:
        for monitor, z in ((self.root.stage.monitor_0, 2), (self.root.stage.monitor_1, 1)):
            monitor.enabled = True
            monitor.z = z
        self.assertEqual(self.names()[0], ["Stage Monitor 0", "Monitor 1", "Other Monitor 0", "Show"])

    def test_a_monitor_moves_with_its_own_field(self) -> None:
        self.root.other.monitor_0.viewer = Place.RIGHT
        self.assertEqual(self.names()[1], ["Other Monitor 0"])

    def test_only_the_counted_viewers_are_listed(self) -> None:
        self.root.viewers.num_viewers = Count.ONE
        self.assertEqual(len(self.names()), 1)

    def test_a_row_writes_the_monitor_s_own_fields(self) -> None:
        self.control._commit_row(0, "enabled", True)
        self.assertTrue(self.root.stage.monitor_0.enabled)
        self.control._commit_z(0, 3.0)
        self.assertEqual(self.root.stage.monitor_0.z, 3)
        self.control._commit_z(0, -2.0)
        self.assertEqual(self.root.stage.monitor_0.z, 0)
        self.control._commit_row(1, "show", False)
        self.assertFalse(self.root.stage.show)
        self.control._commit_viewer(1, False)
        self.assertEqual(self.root.viewers.enabled, [True, False])

    def test_it_works_on_the_mirror(self) -> None:
        copy = mirror.build_mirror(mirror.describe(self.root))
        viewers = copy.children["viewers"]
        viewers.monitors = self.root.viewers.monitors
        control = type(self.control)(viewers, "enabled", viewers.fields["enabled"], copy)
        self.assertEqual([row.label for row in control.rows], ["Stage Monitor 0", "Show", "Monitor 1", "Other Monitor 0"])

    def test_unbind_ends_it(self) -> None:
        layouts = len(self.control.layouts)
        self.control.unbind()
        self.root.other.monitor_0.z = 4
        self.root.viewers.enabled = [False, False]
        self.assertEqual(len(self.control.layouts), layouts)


class Drops(BaseSettings):
    stages = Field([""], access=Field.READ)
    recent = Field([0], access=Field.READ, joined=True)
    totals = Field([0], access=Field.READ, joined=True)


class TestDropsReadout(unittest.TestCase):
    """The chips of the drops row; no element is drawn."""

    def setUp(self) -> None:
        def fill(control: Any, chips: list[tuple[str, bool]]) -> None:
            control.chips = chips
            control.fills = getattr(control, "fills", 0) + 1

        def build(control: Any) -> None:
            control.show(control.shown)

        self.settings = Drops()
        self.settings.initialize()
        self.write([], [], [])
        cls: Any = type("Bare", (DropsReadout,), {"widget": None, "_fill": fill, "build": build})
        self.control = cls(self.settings, "stages", self.settings.fields["stages"])

    def write(self, stages: list[str], recent: list[int], totals: list[int]) -> None:
        self.settings.stages = stages
        self.settings.recent = recent
        self.settings.totals = totals

    def test_without_drops_there_is_no_chip(self) -> None:
        self.assertEqual(self.control.chips, [])

    def test_a_chip_is_red_while_its_stage_dropped_over_the_last_10_s(self) -> None:
        self.write(["Camera 0", "PoseEstimator"], [0, 3], [4, 12])
        self.assertEqual(self.control.chips, [("Camera 0 0/4", False), ("PoseEstimator 3/12", True)])
        self.settings.recent = [0, 0]
        self.assertEqual(self.control.chips, [("Camera 0 0/4", False), ("PoseEstimator 0/12", False)])

    def test_lists_of_different_lengths_wait_for_the_next_change(self) -> None:
        self.write(["A"], [1], [1])
        fills = self.control.fills
        self.settings.stages = ["A", "B"]
        self.settings.recent = [1, 2]
        self.assertEqual(self.control.fills, fills)
        self.settings.totals = [1, 2]
        self.assertEqual(self.control.chips, [("A 1/1", True), ("B 2/2", True)])

    def test_unbind_ends_it(self) -> None:
        self.control.unbind()
        self.write(["A"], [1], [1])
        self.assertEqual(self.control.chips, [])


class CamReadings(BaseSettings):
    latency = Field(0.0, access=Field.READ, label="Video", unit="ms")
    latency_p99 = Field(0.0, access=Field.READ, joined=True, unit="ms")
    temperature = Field(0.0, access=Field.READ, unit="°C")


class Cam(BaseSettings):
    readings = Group(CamReadings)


class OneCamera(BaseSettings):
    cam_0 = Group(Cam)


class TwoCameras(BaseSettings):
    cam_0 = Group(Cam)
    cam_1 = Group(Cam)


class TestPinnedReadout(unittest.TestCase):
    """A chip's text; no element is drawn."""

    @staticmethod
    def text(settings: BaseSettings, name: str, cam_id: str | None) -> str:
        def build(control: Any) -> None:
            control.unit = f" {control.field.unit}"

        cls: Any = type("Bare", (PinnedReadout,), {"widget": None, "build": build})
        control = cls(settings, name, settings.fields[name], cam_id)
        return control._text(control.value())

    def test_milliseconds_are_whole_and_another_unit_is_not(self) -> None:
        readings = CamReadings(latency=12.4, latency_p99=17.6, temperature=51.26)
        self.assertEqual(self.text(readings, "latency", None), "Video 12/18 ms")
        self.assertEqual(self.text(readings, "temperature", None), "Temperature 51.3 °C")

    def test_with_several_cameras_the_label_has_the_id(self) -> None:
        root = TwoCameras()
        root.cam_1.readings.latency = 12.0
        root.cam_1.readings.latency_p99 = 18.0
        ids = cam_ids(root)
        self.assertEqual(self.text(root.cam_0.readings, "latency", ids.get(id(root.cam_0.readings))), "Video 0 0/0 ms")
        self.assertEqual(self.text(root.cam_1.readings, "latency", ids.get(id(root.cam_1.readings))), "Video 1 12/18 ms")

    def test_with_one_camera_the_label_has_no_id(self) -> None:
        self.assertEqual(cam_ids(OneCamera()), {})


class TestRegistry(unittest.TestCase):
    def test_every_widget_has_a_control(self):
        self.assertEqual(set(CONTROLS), set(Widget))

    def test_fallback_for_a_list_of_anything_but_enums(self):
        probe = Probe()
        self.assertIs(control_class(probe.fields["names"]), Fallback)
        self.assertIs(control_class(probe.fields["modes"]), CONTROLS[Widget.checklist])
        self.assertIs(control_class(probe.fields["gain"]), CONTROLS[Widget.slider])


class TestHelpers(unittest.TestCase):
    def test_generate_label(self):
        self.assertEqual(generate_label("min_cutoff"), "Min Cutoff")
        self.assertEqual(generate_label("TCP_PORT"), "TCP PORT")
        self.assertEqual(generate_label("x"), "X")

    def test_access_css_class(self):
        probe = Probe()
        self.assertEqual(access_css_class(probe.fields["gain"]), "poser-input")
        self.assertEqual(access_css_class(probe.fields["readout"]), "poser-feedback")
        self.assertEqual(access_css_class(probe.fields["port"]), "poser-init")

    def test_format_time(self):
        self.assertEqual(format_time(0.0), "0:00.0")
        self.assertEqual(format_time(65.3), "1:05.3")

    def test_format_readout(self):
        self.assertEqual(format_readout(True), "on")
        self.assertEqual(format_readout(Mode.B), "B")
        self.assertEqual(format_readout(1.26), "1.3")
        self.assertEqual(format_readout(7), "7")
        self.assertEqual(format_readout(Color(1.0, 0.0, 0.0)), str(Color(1.0, 0.0, 0.0)))
        self.assertEqual(format_readout(Point2f(1.0, 2.0)), str(Point2f(1.0, 2.0)))
        self.assertEqual(format_readout(Rect(0.0, 0.0, 1.0, 1.0)), str(Rect(0.0, 0.0, 1.0, 1.0)))


if __name__ == "__main__":
    unittest.main()
