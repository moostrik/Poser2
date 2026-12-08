"""The Control base class through a fake subclass, the registry, and the pure helpers."""

import unittest
from enum import Enum
from types import SimpleNamespace
from typing import Any

from modules.settings import BaseSettings, Field, Group, Widget, mirror
from modules.utils import Color, Point2f, Rect

from ..controls import (CONTROLS, Checklist, Control, Fallback, SlotLayerList, SlotLayerLists, Layers, ListSource, PinnedReadout, Order, Playlist, SortableList, SwitchList,
                        control_class, format_readout, format_time, generate_label, hide_css_class)
from ..page import _list_group, cam_ids


class Mode(Enum):
    A = 1
    B = 2


class Probe(BaseSettings):
    gain = Field(1.0, min=0.0, max=10.0)
    level = Field(0.0)
    readout = Field(0.5, access=Field.DISPLAY)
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
        self.assertTrue(gain.bound)        # EDIT, the default: the app's writes show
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
        parts._moved(0, 1)
        self.assertEqual(self.lists.parts, [Part.A, Part.C])
        parts._check(Part.A, False)
        self.assertEqual((self.lists.parts, parts.order), ([Part.C], [Part.C, Part.A, Part.B]))

    def test_an_order_holds_every_member(self):
        parts = self.make(Order, "all_parts")
        self.assertEqual((parts.order, parts.active), ([Part.B, Part.C, Part.A], set(Part)))
        parts._moved(2, 1)
        self.assertEqual(self.lists.all_parts, [Part.B, Part.A, Part.C])


class Switches(BaseSettings):
    viewports = Field([True, False])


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
        self.control = cls(self.settings, "viewports", self.settings.fields["viewports"])

    def shown(self) -> list[bool]:
        return [switch.on for switch in self.control.switches]

    def test_a_switch_writes_its_item(self) -> None:
        self.control._commit_item(1, True)
        self.assertEqual(self.settings.viewports, [True, True])

    def test_a_value_of_another_length_rebuilds_the_switches(self) -> None:
        self.settings.viewports = [False, True]
        self.assertEqual(self.shown(), [False, True])
        self.settings.viewports = [True, False, True]
        self.assertEqual(self.shown(), [True, False, True])


class ShownKind(Enum):
    MOTION = 0


class Shown(Enum):
    FINAL = 0
    MOTION_0 = 1
    MOTION_1 = 2
    POSE = 3

    @property
    def kind(self) -> ShownKind | None:
        return ShownKind.MOTION if self.name.startswith("MOTION") else None


class Look(BaseSettings):
    scale = Field(1.0)


class ViewportLists(BaseSettings):
    viewport_0 = Field([Shown.FINAL], widget=Widget.layer_list)
    viewport_1 = Field([], element=Shown, widget=Widget.layer_list)
    viewport_2 = Field([], element=Shown, widget=Widget.layer_list)


class LayerRoot(BaseSettings):
    viewports = Group(ViewportLists)
    monitors = Group(Look, layers=True)


class TestLayerList(unittest.TestCase):
    """The order a list writes, the kinds it can add and the rows it builds; no element is drawn."""

    def setUp(self) -> None:
        def build(control: Any) -> None:
            control.members = list(Shown)
            control.free_shown = []
            control.container = SimpleNamespace(id=id(control))
            control.menu = SimpleNamespace(close=lambda: None)
            control._take(control.shown)
            control.use = ""
            control._rebuild()
            control.lists.changed()

        def rebuild(control: Any) -> None:
            control.rows = list(control.order)

        def show_free(control: Any) -> None:
            control.free_shown.append(control.lists.free_kinds(control))

        def show_use(control: Any, *, new: bool, hidden: bool) -> None:
            control.use = "new" if new else "hidden" if hidden else ""

        self.cls: Any = type("Bare", (SlotLayerList,), {"widget": None, "build": build, "_rebuild": rebuild,
                                                    "_show_free": show_free, "show_use": show_use})
        self.root = LayerRoot()
        self.root.initialize()
        viewports = self.root.viewports
        self.lists = SlotLayerLists([ListSource(viewports, name) for name in ("viewport_0", "viewport_1", "viewport_2")])
        self.output = self.cls(viewports, "viewport_0", viewports.fields["viewport_0"], None, lists=self.lists)
        self.other = self.cls(viewports, "viewport_1", viewports.fields["viewport_1"], None, lists=self.lists)
        self.third = self.cls(viewports, "viewport_2", viewports.fields["viewport_2"], None, lists=self.lists)

    def test_the_lists_in_use_show_then_one_new_list(self) -> None:
        self.assertEqual([self.output.use, self.other.use, self.third.use], ["", "new", "hidden"])
        self.lists._dropped("POSE", id(self.other), 0)
        self.assertEqual([self.output.use, self.other.use, self.third.use], ["", "", "new"])
        self.output._remove(0)
        self.assertEqual([self.output.use, self.other.use, self.third.use], ["", "", "new"])   # the first always
        self.other._remove(0)
        self.assertEqual([self.output.use, self.other.use, self.third.use], ["", "new", "hidden"])

    def test_a_kind_is_its_slots_and_a_member_without_one_is_its_own(self) -> None:
        self.assertEqual(self.lists.kinds, {"FINAL": [Shown.FINAL], "MOTION": [Shown.MOTION_0, Shown.MOTION_1],
                                            "POSE": [Shown.POSE]})
        self.assertEqual(self.lists.labels["MOTION"], "Motion")

    def test_a_kind_adds_its_first_free_slot_at_the_end(self) -> None:
        self.assertEqual(self.output.free_shown[-1], ["MOTION", "POSE"])
        self.output._pick("MOTION")
        self.assertEqual(self.root.viewports.viewport_0, [Shown.FINAL, Shown.MOTION_0])
        self.other._pick("MOTION")
        self.assertEqual(self.root.viewports.viewport_1, [Shown.MOTION_1])
        self.assertEqual(self.output.free_shown[-1], ["POSE"])
        self.assertEqual(self.other.free_shown[-1], ["POSE"])

    def test_a_drop_puts_the_slot_at_its_index(self) -> None:
        self.output.insert("POSE", 0)
        self.assertEqual(self.root.viewports.viewport_0, [Shown.POSE, Shown.FINAL])
        self.lists._dropped("MOTION", id(self.output), 1)
        self.assertEqual(self.root.viewports.viewport_0, [Shown.POSE, Shown.MOTION_0, Shown.FINAL])

    def test_a_kind_without_a_free_slot_adds_nothing(self) -> None:
        self.output.insert("FINAL", 0)
        self.assertEqual(self.root.viewports.viewport_0, [Shown.FINAL])

    def test_a_slot_a_file_has_in_two_lists_stays(self) -> None:
        self.root.viewports.viewport_1 = [Shown.FINAL]
        self.assertEqual((self.root.viewports.viewport_0, self.root.viewports.viewport_1), ([Shown.FINAL], [Shown.FINAL]))
        self.assertEqual(self.other.rows, [Shown.FINAL])

    def test_it_moves_and_removes_a_layer(self) -> None:
        self.output._pick("POSE")
        self.output._moved(1, 0)
        self.assertEqual(self.root.viewports.viewport_0, [Shown.POSE, Shown.FINAL])
        self.output._remove(1)
        self.assertEqual(self.root.viewports.viewport_0, [Shown.POSE])
        self.assertEqual(self.output.free_shown[-1], ["FINAL", "MOTION"])

    def test_a_changed_list_rebuilds_the_rows(self) -> None:
        self.root.viewports.viewport_0 = [Shown.POSE, Shown.FINAL]
        self.assertEqual(self.output.rows, [Shown.POSE, Shown.FINAL])
        self.assertEqual(self.output.free_shown[-1], ["MOTION"])

    def test_a_row_is_the_card_of_its_member_s_settings(self) -> None:
        built: list[tuple[str, BaseSettings | None]] = []

        def build_card(name: str, settings: BaseSettings | None, header: Any, controls: list) -> None:
            built.append((name, settings))

        rows: Any = type("Rows", (SlotLayerList,), {"widget": None, "build": lambda control: None})
        control = rows.__new__(rows)
        monitors = LayerMonitors()
        control.layers = Layers(monitors, build_card)
        control.order = [Shown.FINAL, Shown.POSE]
        control.card_controls = []
        control.container = Slot()
        control.list = SimpleNamespace(pad=lambda count: None)
        control._rebuild()
        # A member without settings is built by the same card builder, as its header alone
        self.assertEqual(built, [("final", monitors.final), ("pose", None)])

    def test_it_works_on_the_mirror(self) -> None:
        copy = mirror.build_mirror(mirror.describe(self.root))
        viewports = copy.children["viewports"]
        mirror.apply(copy, mirror.values(self.root))
        control = self.cls(viewports, "viewport_0", viewports.fields["viewport_0"], None)
        self.assertEqual([member.name for member in control.rows], ["FINAL"])
        self.assertEqual(control.free_shown[-1], ["MOTION", "POSE"])
        self.assertTrue(getattr(type(copy), "monitors").layers)

    def test_a_row_dragged_into_another_list_moves_there(self) -> None:
        self.output._pick("POSE")
        self.output._carried(1, id(self.other), 0)
        self.assertEqual((self.root.viewports.viewport_0, self.root.viewports.viewport_1), ([Shown.FINAL], [Shown.POSE]))
        self.root.viewports.viewport_0 = [Shown.FINAL, Shown.POSE]     # as a settings file may hold it
        self.root.viewports.viewport_1 = [Shown.FINAL]
        self.output._carried(0, id(self.other), 0)       # the list holds it already: it only leaves the first
        self.assertEqual((self.root.viewports.viewport_0, self.root.viewports.viewport_1), ([Shown.POSE], [Shown.FINAL]))
        self.output._carried(0, -1, 0)                   # no such list: nothing moves
        self.assertEqual(self.root.viewports.viewport_0, [Shown.POSE])

    def test_a_kind_without_settings_goes_in_every_list_once(self) -> None:
        viewports = self.root.viewports
        lists = SlotLayerLists([ListSource(viewports, name) for name in ("viewport_0", "viewport_1", "viewport_2")],
                           Layers(SlotMonitors(), lambda *_: None))
        output = self.cls(viewports, "viewport_0", viewports.fields["viewport_0"], None, lists=lists)
        other = self.cls(viewports, "viewport_1", viewports.fields["viewport_1"], None, lists=lists)
        self.assertEqual(lists.everywhere, {"FINAL"})
        self.assertEqual(output.free_shown[-1], ["MOTION", "POSE"])     # the output holds Final already
        self.assertEqual(other.free_shown[-1], ["FINAL", "MOTION", "POSE"])
        lists._dropped("FINAL", id(other), 0)
        lists._dropped("FINAL", id(other), 0)
        self.assertEqual((viewports.viewport_0, viewports.viewport_1), ([Shown.FINAL], [Shown.FINAL]))
        self.assertIn("FINAL", lists.free_kinds())      # its chip stays lit

    def test_a_group_of_a_switch_and_one_list_shows_as_that_list(self) -> None:
        groups = ViewportGroups()
        groups.initialize()
        self.assertIsNone(_list_group("other", self.root.viewports))
        source = _list_group("viewport_1", groups.viewport_1)
        self.assertEqual(source, ListSource(groups.viewport_1, "layers", label="Viewport 1", switch="enabled"))
        assert source is not None
        lists = SlotLayerLists([ListSource(groups.viewport_0, "layers", "Viewport 0", "enabled"), source])
        output = self.cls(groups.viewport_0, "layers", groups.viewport_0.fields["layers"], None, lists=lists)
        other = self.cls(groups.viewport_1, "layers", groups.viewport_1.fields["layers"], None, lists=lists)
        self.assertEqual(other.source.label, "Viewport 1")
        self.assertEqual(output.free_shown[-1], ["MOTION", "POSE"])
        lists._dropped("MOTION", id(other), 0)
        lists._dropped("MOTION", id(output), 1)
        self.assertEqual((groups.viewport_0.layers, groups.viewport_1.layers),
                         ([Shown.FINAL, Shown.MOTION_1], [Shown.MOTION_0]))

    def test_unbind_ends_it(self) -> None:
        shown = len(self.output.free_shown)
        self.output.unbind()
        self.root.viewports.viewport_0 = [Shown.POSE]
        self.assertEqual(len(self.output.free_shown), shown)


class ViewportGroup(BaseSettings):
    enabled = Field(True)
    layers = Field([], element=Shown, widget=Widget.layer_list)


class ViewportGroups(BaseSettings):
    viewport_0 = Group(ViewportGroup, defaults={"layers": [Shown.FINAL]})
    viewport_1 = Group(ViewportGroup)


class LayerMonitors(BaseSettings):
    final = Group(Look)


class SlotMonitors(BaseSettings):
    """Settings for every member but Final."""
    motion_0 = Group(Look)
    motion_1 = Group(Look)
    pose = Group(Look)


class Slot:
    """A stand-in for a NiceGUI container: cleared, and entered by the rows."""

    def clear(self) -> None:
        pass

    def __enter__(self) -> "Slot":
        return self

    def __exit__(self, *_: Any) -> None:
        pass


class CamReadings(BaseSettings):
    latency = Field(0.0, access=Field.DISPLAY, label="Video", unit="ms")
    temperature = Field(0.0, access=Field.DISPLAY, unit="°C")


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
        readings = CamReadings(latency=12.4, temperature=51.26)
        self.assertEqual(self.text(readings, "latency", None), "Video 12 ms")
        self.assertEqual(self.text(readings, "temperature", None), "Temperature 51.3 °C")
        self.assertEqual(self.text(CamReadings(latency=float('nan')), "latency", None), "Video – ms")

    def test_with_several_cameras_the_label_has_the_id(self) -> None:
        root = TwoCameras()
        root.cam_1.readings.latency = 12.0
        ids = cam_ids(root)
        self.assertEqual(self.text(root.cam_0.readings, "latency", ids.get(id(root.cam_0.readings))), "Video 0 0 ms")
        self.assertEqual(self.text(root.cam_1.readings, "latency", ids.get(id(root.cam_1.readings))), "Video 1 12 ms")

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

    def test_hide_css_class(self):
        probe = Probe()
        self.assertEqual(hide_css_class(probe.fields["gain"]), "poser-input")
        self.assertEqual(hide_css_class(probe.fields["readout"]), "poser-feedback")
        self.assertEqual(hide_css_class(probe.fields["port"]), "poser-init")
    def test_format_time(self):
        self.assertEqual(format_time(0.0), "0:00.0")
        self.assertEqual(format_time(65.3), "1:05.3")

    def test_format_readout(self):
        self.assertEqual(format_readout(True), "on")
        self.assertEqual(format_readout(Mode.B), "B")
        self.assertEqual(format_readout(1.26), "1.3")
        self.assertEqual(format_readout(31.0), "31")                 # a whole float, as a latency in whole ms
        self.assertEqual(format_readout(float('nan')), "–")          # no value
        self.assertEqual(format_readout(7), "7")
        self.assertEqual(format_readout(Color(1.0, 0.0, 0.0)), str(Color(1.0, 0.0, 0.0)))
        self.assertEqual(format_readout(Point2f(1.0, 2.0)), str(Point2f(1.0, 2.0)))
        self.assertEqual(format_readout(Rect(0.0, 0.0, 1.0, 1.0)), str(Rect(0.0, 0.0, 1.0, 1.0)))


if __name__ == "__main__":
    unittest.main()
