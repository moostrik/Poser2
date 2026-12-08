"""The controls: one ``Control`` class per Widget, each tying a Field to the NiceGUI elements that show it.

The base class owns what every control shares: the label and tooltip, the read-only state, the bind
that shows a value the moment the mirror is set, the commit of a value the user entered and the echo
guard that keeps the bind from pushing that value back. A subclass writes only its elements: ``build``
creates them in the current slot, ``show`` puts a value into them. ``CONTROLS`` maps each Widget to its class.
Their layout principles are in PANEL.md, *The controls*.
"""

from __future__ import annotations

import json
import math
from enum import Enum
from typing import Any, Callable, ClassVar, NamedTuple, Protocol, TypeVar, cast, get_args

from nicegui import ui
from nicegui.events import SortableEventArguments

from modules.settings import BaseSettings, Field, Access, Widget
from modules.utils import Color, Point2f, Rect, Verdict

from .chip_row import ChipRow
from .drag_number import CHANGE_THROTTLE, DragNumber
from .highlight import Highlight

VALUE_DIGITS: int = 3       # the room a status badge keeps for its value
COLUMNS: int = 12           # the columns of a group's grid
GROUP_DEPTHS: int = 3       # the fills of nested group boxes, a step lighter each (panel.css); deeper ones keep the last
# The columns a widget spans at least: a list a third of the row, a layer list half of it, so two sit side by side; a
# timeline and a textarea the whole row
SPANS: dict[Widget, int] = {
    Widget.switch: 2, Widget.button: 1, Widget.status: 2,
    Widget.slider: 4, Widget.log_slider: 4, Widget.number: 2, Widget.number_field: 2,
    Widget.timeline: 12,
    Widget.select: 4, Widget.radio: 4,
    Widget.input: 4, Widget.ip_field: 4, Widget.textarea: 12, Widget.text_select: 4, Widget.path_select: 4,
    Widget.color: 3, Widget.color_alpha: 4, Widget.point2f: 3, Widget.rect: 5,
    Widget.checklist: 4, Widget.playlist: 4, Widget.order: 4, Widget.number_list: 4, Widget.switch_list: 4,
    Widget.layer_list: 6,
}

# A light's class (its filled color, panel.css) by its verdict's name: the panel's own enum is made from the description
VERDICT_CLASSES: dict[str, str] = {Verdict.GREY.name: "poser-light-unknown", Verdict.GREEN.name: "poser-light-ok",
                                   Verdict.AMBER.name: "poser-light-warning", Verdict.RED.name: "poser-light-error"}

ElementT = TypeVar('ElementT', bound=ui.element)

ICON_BUTTON = "dense flat :ripple=false"     # the props of an icon that is a button (`.poser-icon-button`, panel.css)


# -- Shared helpers ----------------------------------------------------------

def generate_label(name: str) -> str:
    """Convert a field or group name to a human-readable label.

    Examples:
        "min_cutoff"  -> "Min Cutoff"
        "TCP_PORT"    -> "TCP PORT"
        "x"           -> "X"
    """
    parts = name.split("_")
    result = []
    for part in parts:
        if part.isupper() and len(part) > 1:
            result.append(part)
        else:
            result.append(part.capitalize())
    return " ".join(result)


def hide_css_class(field: Field) -> str:
    """The CSS marker class a tab's toggles hide a field by: its access level's."""
    if field.access is Access.INIT:
        return "poser-init"
    if field.access is Access.DISPLAY:
        return "poser-feedback"
    return "poser-input"  # EDIT


def format_readout(value: Any) -> str:
    """A read-only value as short text for a pinned chip: a dash for NaN, a whole float without its decimal."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, float):
        if math.isnan(value):
            return "–"
        return f"{value:.0f}" if value.is_integer() else f"{value:.1f}"
    return str(value)


def _lock_prop(locked: bool, *, readonly: bool = True) -> str:
    """Return the Quasar prop suffix that locks a read-only control.

    ``readonly`` keeps hover events alive (tooltips) and the value legible;
    ``disable`` sets ``pointer-events:none`` on q-field controls, so it is used
    only for components without a ``readonly`` prop (QToggle, QBtn).
    """
    if not locked:
        return ""
    return " readonly" if readonly else " disable"


def _attach_tooltip(element, description: str | None):
    """Attach a tooltip to a native labeled control when a description exists."""
    if description:
        with element:
            ui.tooltip(description).props('delay=500')
    return element


def _commit_typed(element, commit: Callable[[Any], None], *, on_enter: bool = True) -> None:
    """Commit a typed input's value on commit-style events rather than per keystroke.

    Uses the native ``change`` DOM event, which bubbles (so it reaches NiceGUI even for the
    custom ``ui.input`` component) and fires on defocus-with-change *and* on each spinner-arrow
    click of a ``<input type=number>``. ``keydown.enter`` covers explicit Enter and ``blur`` is a
    harmless backup for the plain ``q-input`` path. All are idempotent — ``Field._apply`` no-ops
    when the value is unchanged."""
    if on_enter:
        element.on("keydown.enter", lambda _e: commit(element.value))
    element.on("change", lambda _e: commit(element.value), [])
    element.on("blur", lambda _e: commit(element.value), [])


def _commit_while_dragging(element, commit: Callable[[Any], None]) -> None:
    """Commit a slider's value as it is dragged, throttled; the last value always arrives."""
    element.on("update:model-value", lambda e: commit(e.args), [None], throttle=CHANGE_THROTTLE)


def _enum_type(field: Field) -> type[Enum] | None:
    """The element type of a ``list[Enum]`` field, None for any other field."""
    args = get_args(field.type_)
    elem = args[0] if args else None
    return elem if isinstance(elem, type) and issubclass(elem, Enum) else None


# -- The base class ------------------------------------------------------------

class Control:
    """One field on the page: a Widget's elements, built in the current slot at construction.

    A control that can change binds its field, and the field its `options` name, and shows the value in
    the callback; `unbind` ends it when the client is gone. ``shown`` is the value the control last
    showed, by ``show`` or ``commit``; the callback compares the field with it, and a write of the
    control's own is not shown back: the echo guard. ``show`` only sets values on the elements it
    built: the callback of another client's commit runs in that client's slot.
    """

    widget: ClassVar[Widget | None] = None      # the Widget this class is registered for
    natural: ClassVar[bool] = False             # its span grows to its own natural width (`fit_natural`)

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if cls.widget is not None:
            CONTROLS[cls.widget] = cls

    def __init__(self, settings: BaseSettings, name: str, field: Field) -> None:
        self.settings = settings
        self.name = name
        self.field = field
        self.label = field.label if field.label is not None else generate_label(name)
        self.description = self._wiring_tooltip(field.description)
        self.locked = field.access is Access.DISPLAY or settings.inactive
        self.bound = self.binds()
        self.shown = self.value()
        self._writing = False
        self.fits = False       # set by `fit`: a box of the control's grows its span to fit a text
        self.title_label: ui.label | None = None    # its name, set by `title`
        self.build()
        self._watched: list[Field] = self.watched() if self.bound else []
        for watched in self._watched:
            settings.bind(watched, self._changed)

    # -- what a subclass writes ------------------------------------------------

    def build(self) -> None:
        """Create the elements in the current slot."""
        raise NotImplementedError

    def show(self, value: Any) -> None:
        """Put *value* into the elements."""
        raise NotImplementedError

    def binds(self) -> bool:
        """Whether the control binds its field: every field but an `INIT` one, which cannot change."""
        return self.field.access is not Access.INIT

    def watched(self) -> list[Field]:
        """The fields whose change the control shows: its own and the one its `options` name."""
        return [f for f in (self.field, self.field.options) if f is not None]

    # -- what every control shares --------------------------------------------

    def value(self) -> Any:
        """What the field holds; a list comes as a copy (``Field.__get__``)."""
        return getattr(self.settings, self.name)

    def write(self, value: Any) -> None:
        """Write *value* to the field without showing it back; ``shown`` is then what the field holds."""
        self._writing = True
        try:
            setattr(self.settings, self.name, value)
        finally:
            self._writing = False
        self.shown = self.value()

    def commit(self, value: Any) -> None:
        """Write *value* to the field and show what the field holds after it."""
        self.write(value)
        self.show(self.shown)

    def refresh(self) -> None:
        """Show the field's value when it changed since the control last showed one."""
        value = self.value()
        if value != self.shown:
            self.shown = value
            self.show(value)

    def unbind(self) -> None:
        """End the bind: the client is gone."""
        for watched in self._watched:
            self.settings.unbind(watched, self._changed)
        self._watched = []

    def _changed(self, _value: Any) -> None:
        if not self._writing:
            self.refresh()

    def _wiring_tooltip(self, description: str) -> str:
        """The description with the field's wiring (shared or source) appended."""
        label = self.settings.wiring_label(self.name)
        if label is None:
            return description
        if description:
            return f"{description}\n({label})"
        return label

    def title(self, *, classes: str = "", hover: bool = True) -> ui.label:
        """A title label with the description as its hover tooltip, unless `hover` is off; a link icon after it when
        the field is one end of a share (`BaseSettings.wiring_label`), whose owner or targets the tooltip names."""
        title = ui.label(self.label).classes(f"poser-field-name {classes}")
        self.title_label = title
        with title:
            if self.settings.wiring_label(self.name) is not None:
                ui.icon("o_link").classes("poser-link-icon")
            if self.description and hover:
                ui.tooltip(self.description).props('delay=500')
        return title

    def box(self, classes: str = "", *, hover: bool = True) -> Any:
        """The widget's box in the current slot, Quasar's outlined dense field (QField), the name inside at its left
        (`prepend`), its hover the title's unless `hover` is off; returns the slot the control goes in, at the right.
        The box is `box_element`."""
        self.box_element: ui.element = ui.element("q-field").props(
            "outlined dense hide-bottom-space" + self.lock()).classes(f"poser-box-field {classes}")
        with self.box_element.add_slot("prepend"):
            self.title(classes="truncate", hover=hover)
        return self.box_element.add_slot("control")

    def named(self, element: ElementT, *, lock: str | None = None) -> ElementT:
        """*element*, a Quasar field (an input, a select), as the widget's box: outlined and dense, the name inside at
        its left (`prepend`), the value at the right. `lock` replaces the lock prop."""
        element.props("outlined dense hide-bottom-space input-class=text-right"
                      + (self.lock() if lock is None else lock)).classes("poser-box-field")
        with element.add_slot("prepend"):
            self.title(classes="truncate")
        return element

    def tooltip(self, element: ElementT) -> ElementT:
        """Attach the description as a tooltip to a control that carries its own label."""
        return _attach_tooltip(element, self.description)

    def fit(self, element: ElementT, texts: list[str]) -> ElementT:
        """Mark *element* as the box whose text the control's span grows to fit: the longest of *texts*, in the box's
        font, in place of what it shows (`panel.fitSpans` in static/panel.js)."""
        element.props["data-fit-texts"] = json.dumps(texts)
        self.fits = True
        return element

    def lock(self, *, readonly: bool = True) -> str:
        """The Quasar prop suffix that locks this control when its field is read-only."""
        return _lock_prop(self.locked, readonly=readonly)

    def step(self) -> int | float:
        """The field's step, or 1 for an int field and 0.01 for a float field."""
        if self.field.step is not None:
            return self.field.step
        return 1 if self.field.type_ is int else 0.01

    def decimals(self) -> int:
        """The decimals a value is shown with: none for an int field, else as many as the step has."""
        if self.field.type_ is int:
            return 0
        step = self.step()
        return max(0, -math.floor(math.log10(step))) if step > 0 else 2


CONTROLS: dict[Widget, type[Control]] = {}     # filled by Control.__init_subclass__


# -- bool controls -------------------------------------------------------------

class Switch(Control):
    """A switch: its whole box is its click target, its name included; the pill shows the state. A read-only one is a
    lamp, lit in the hue when on and dark when off."""
    widget = Widget.switch
    natural = True

    def build(self) -> None:
        if self.field.access is Access.DISPLAY:
            with self.box():
                self.lamp = ui.element("span").classes("poser-lamp poser-bool-lamp")
            self.show(self.shown)
            return
        with self.box("poser-switch-box"):
            self.element = ui.switch(value=self.shown).props("dense" + self.lock(readonly=False))
            # A Quasar field passes no click on, so the whole box is a plain element laid over it (panel.css)
            hit = ui.element("div").classes("poser-switch-hit")
        if not self.locked:
            hit.on("click", lambda: self.commit(not self.value()))

    def show(self, value: Any) -> None:
        if self.field.access is Access.DISPLAY:
            if value:
                self.lamp.classes(add="poser-lamp-on")
            else:
                self.lamp.classes(remove="poser-lamp-on")
            return
        self.element.set_value(value)


VERDICT_WORDS: dict[str, str] = {Verdict.GREY.name: "", Verdict.GREEN.name: "OK", Verdict.AMBER.name: "WARNING",
                                 Verdict.RED.name: "ERROR"}


class Status(Control):
    """A status light: its name, the verdict's word or, with ``options`` naming the field of its value, that value,
    and a flat lamp at the right in its verdict's color (`Verdict`), the box's edge in that color. Its verdict's words
    all lie in one place, only the verdict's shown, so the light keeps the width of its widest word. Its hover, over
    the whole light, is the text of the field its ``reason`` names while that is not empty, else its description."""
    widget = Widget.status
    natural = True

    def __init__(self, settings: BaseSettings, name: str, field: Field) -> None:
        self._values: list[Field] = [field.options] if field.options is not None else []
        self._reason: Field | None = field.reason
        super().__init__(settings, name, field)

    def watched(self) -> list[Field]:
        return [self.field, *self._values, *([self._reason] if self._reason is not None else [])]

    def value(self) -> Any:
        """The verdict, the values shown and the reason."""
        reason: str = getattr(self.settings, self._reason.name) if self._reason is not None else ""
        return super().value(), [getattr(self.settings, field.name) for field in self._values], reason

    def build(self) -> None:
        self.words: dict[str, ui.label] = {}
        with self.box("poser-status", hover=False):
            if self._values:
                self.text = ui.label().classes("poser-value")
            else:
                with ui.element("span").classes("poser-words"):
                    self.words = {name: ui.label(word).classes("poser-value") for name, word in VERDICT_WORDS.items()}
            ui.element("span").classes("poser-lamp")
        with self.box_element:
            self.hover: ui.tooltip = ui.tooltip(self.description).props('delay=500')
        self.show(self.shown)

    def show(self, value: Any) -> None:
        verdict, values, reason = value
        hover: str = reason or self.description
        self.hover.set_text(hover)
        self.hover.set_visibility(bool(hover))
        if self._values:
            self.text.set_text(format_readout(values[0]))
        for name, word in self.words.items():
            if name == verdict.name:
                word.classes(add="poser-word-shown")
            else:
                word.classes(remove="poser-word-shown")
        self.box_element.classes(add=VERDICT_CLASSES[verdict.name],
                                 remove=" ".join(c for name, c in VERDICT_CLASSES.items() if name != verdict.name))


class ActionButton(Control):
    """A button that fires the field's callbacks: a box with a white edge, its word centered, in the group's hue only while
    pressed; it holds no value and binds nothing."""
    widget = Widget.button
    natural = True

    def build(self) -> None:
        self.button = ui.button(self.label, on_click=lambda: self.field.fire(self.settings), color=None).props(
            "unelevated no-caps :ripple=false" + self.lock(readonly=False)).classes("poser-button")
        _attach_tooltip(self.button, self.description or None)

    def show(self, value: Any) -> None:
        pass

    def binds(self) -> bool:
        return False


# -- numeric controls ----------------------------------------------------------

def format_time(seconds: float) -> str:
    """Seconds as a timeline shows them: ``1:05.3``."""
    minutes: int = int(seconds // 60)
    return f"{minutes}:{seconds - minutes * 60:04.1f}"


# A press on the bar, heard before the range: left to itself, the range pulls the nearest handle to
# the press, with any mouse button. Only the left button on a handle gets through; the left button
# beside one sends where on the bar it was, as a fraction.
BAR_PRESS: str = """(e) => {
    if (!e.button && e.target.closest('.q-slider__thumb')) return;
    e.stopPropagation();
    e.preventDefault();
    if (e.button) return;
    const track = e.currentTarget.querySelector('.q-slider__track').getBoundingClientRect();
    const x = e.touches ? e.touches[0].clientX : e.clientX;
    emit(Math.min(Math.max((x - track.left) / track.width, 0), 1));
}"""


class Timeline(Control):
    """One bar with two handles, filling from the in handle up to the position, the in time before it, the out time
    and the position after it.

    The field holds the handles as fractions of the length; ``options`` names a field with the
    position and the length in seconds. The times follow a handle while it is dragged, and the
    field is written only when the handle is let go. Until then ``drag`` names the field that
    hears where the dragged handle is, and it goes to -1 on release. A press on the bar beside the
    handles moves neither: ``seek`` names the field that hears where it was, and it goes straight
    back to -1. The fill is a CSS variable on the bar's parent, not on the range, so a position
    update leaves a drag alone.
    """
    widget = Widget.timeline

    def build(self) -> None:
        assert self.field.options is not None and self.field.drag is not None and self.field.seek is not None
        self.position_field = self.field.options
        self.drag_field = self.field.drag
        self.seek_field = self.field.seek
        self.position: list[float] = self._read_position()
        with self.box():
            self.in_time = ui.label().classes("poser-value")
            with ui.element("div").classes("poser-timeline") as self.bar:
                self.range = ui.range(min=0.0, max=1.0, step=0.0001, value=self._handles(self.shown)).props(
                    "dense" + self.lock()).classes("w-full")
            self.out_time = ui.label().classes("poser-value")
            self.head_time = ui.label().classes("poser-value poser-dim")
        self._show_times(self.shown)
        self._show_position()
        self.range.on_value_change(lambda _e: (self._show_times(self._dragged()), self._show_position()))
        if not self.locked:
            _commit_while_dragging(self.range, self._drag)
            self.range.on("change", lambda e: self._release(e.args), [None])
            for press in ("mousedown.capture", "touchstart.capture"):
                self.bar.on(press, lambda e: self._seek(e.args), js_handler=BAR_PRESS)

    def _seek(self, position: float) -> None:
        setattr(self.settings, self.seek_field.name, position)
        setattr(self.settings, self.seek_field.name, -1.0)

    def _drag(self, handles: dict[str, float]) -> None:
        """Pass on the handle that left where the field has it. Neither did for the throttle's last
        event, which can arrive after the release."""
        start, end = self.shown
        if handles["min"] != start:
            setattr(self.settings, self.drag_field.name, handles["min"])
        elif handles["max"] != end:
            setattr(self.settings, self.drag_field.name, handles["max"])

    def _release(self, handles: dict[str, float]) -> None:
        self.commit([handles["min"], handles["max"]])
        setattr(self.settings, self.drag_field.name, -1.0)

    def binds(self) -> bool:
        return True

    def refresh(self) -> None:
        position: list[float] = self._read_position()
        if position != self.position:
            self.position = position
            self._show_position()
            self._show_times(self._dragged())
        super().refresh()

    def show(self, value: Any) -> None:
        self.range.set_value(self._handles(value))

    @staticmethod
    def _handles(value: list[float]) -> dict[str, float]:
        return {"min": value[0], "max": value[1]}

    def _read_position(self) -> list[float]:
        return getattr(self.settings, self.position_field.name)

    def _dragged(self) -> list[float]:
        """Where the handles stand now, which during a drag is not what the field holds."""
        handles = self.range.value
        assert handles is not None
        return [handles["min"], handles["max"]]

    def _show_times(self, value: list[float]) -> None:
        length: float = self.position[1]
        self.in_time.set_text(format_time(value[0] * length))
        self.out_time.set_text(format_time(value[1] * length))

    def _show_position(self) -> None:
        position, length = self.position
        start, end = self._dragged()
        head: float = position / length if length > 0.0 else 0.0
        played: float = (head - start) / (end - start) if end > start else 0.0
        self.bar.style(f"--played: {100.0 * max(0.0, min(1.0, played)):.2f}%")
        self.head_time.set_text(format_time(position))


SLIDER_ROOM: list[str] = ["0" * 14]     # the text a slider's span fits: room for its track and its value


class Slider(Control):
    """A slider with its value beside it, dragged per digit; the value commits clamped."""
    widget = Widget.slider

    def build(self) -> None:
        field = self.field
        assert field.min is not None and field.max is not None
        step = self.step()
        with self.box():
            self.slider = ui.slider(min=field.min, max=field.max, step=step, value=self.shown).props(
                "dense" + self.lock()).classes("poser-slider")
            self.number = DragNumber(self.shown, min=field.min, max=field.max, step=step, decimals=self.decimals(),
                                     readonly=self.locked)
        self.fit(self.box_element, SLIDER_ROOM)
        if self.locked:
            return
        self.slider.on_value_change(lambda e: self.number.set_value(e.value) if e.value is not None else None)
        _commit_while_dragging(self.slider, lambda val: self.commit(field.type_(val)) if val is not None else None)
        self.number.on_change(lambda val: self.commit(field.type_(val)) if val is not None else None)

    def show(self, value: Any) -> None:
        self.slider.set_value(value)
        self.number.set_value(value)


def log_position(value: float) -> float:
    """A log slider's position of a value: its base-10 logarithm."""
    return math.log10(value)


def log_value(position: float) -> float:
    """The value at a log slider's position, rounded to 3 significant digits."""
    return float(f"{10.0 ** position:.3g}")


def log_decimals(value: float) -> int:
    """The decimals that show a log slider's value to 3 significant digits."""
    return max(0, 2 - math.floor(math.log10(value))) if value > 0 else 2


def log_width(low: float, high: float) -> int:
    """The characters of the widest text a log slider's value between *low* and *high* shows: its ends and each
    decade's widest, 9.99 of it, between them."""
    values: list[float] = [low, high]
    if low > 0:
        values += [9.99 * 10.0 ** k for k in range(math.floor(math.log10(low)), math.floor(math.log10(high)) + 1)
                   if low <= 9.99 * 10.0 ** k <= high]
    return max(len(f"{v:.{log_decimals(v)}f}") for v in values)


class LogSlider(Control):
    """A slider over log10(min)..log10(max), its track tapered, with the real value beside it, dragged per digit."""
    widget = Widget.log_slider

    def build(self) -> None:
        field = self.field
        assert field.min is not None and field.max is not None
        value: float = self._clamp(self.shown)
        with self.box():
            self.slider = ui.slider(min=log_position(field.min), max=log_position(field.max), step=0.01,
                                    value=log_position(value)).props("dense" + self.lock()).classes(
                                        "poser-slider poser-log-slider")
            self.number = DragNumber(self.shown, min=field.min, max=field.max, step=0.001,
                                     decimals=log_decimals(value), readonly=self.locked,
                                     width=log_width(field.min, field.max))
        self.fit(self.box_element, SLIDER_ROOM)
        if self.locked:
            return
        _commit_while_dragging(self.slider, lambda pos: self.commit(
            field.type_(self._clamp(log_value(pos)))) if pos is not None else None)

        def commit_number(val: float | None) -> None:
            if val is not None:
                self.commit(field.type_(self._clamp(float(f"{val:.3g}"))))
                self.slider.set_value(log_position(self.shown))
        self.number.on_change(commit_number)

    def _clamp(self, v: float) -> float:
        assert self.field.min is not None and self.field.max is not None
        return max(self.field.min, min(self.field.max, v))

    def commit(self, value: Any) -> None:
        """Write the value and show it in the number only: the slider stands where the user put it,
        and the committed value's position lies between its steps."""
        self.write(value)
        self._show_number(self.shown)

    def _show_number(self, value: float) -> None:
        self.number.set_decimals(log_decimals(value))
        self.number.set_value(value)

    def show(self, value: Any) -> None:
        self.slider.set_value(log_position(self._clamp(value)))
        self._show_number(value)


class Number(Control):
    """A number dragged per digit; with a min and a max, a small upright bar beside it shows where it sits in its
    range."""
    widget = Widget.number
    natural = True

    def build(self) -> None:
        field = self.field
        with self.box():
            self.number = DragNumber(self.shown, min=field.min, max=field.max, step=self.step(),
                                     decimals=self.decimals(), readonly=self.locked, bar=True)
        if not self.locked:
            self.number.on_change(lambda val: self.commit(field.type_(val)) if val is not None else None)

    def show(self, value: Any) -> None:
        self.number.set_value(value)


# -- enum controls -------------------------------------------------------------

def enum_options(field: Field) -> dict[Enum, str]:
    """An enum field's members and their labels: a member's own `label` where it has one, else its
    name; with `min`/`max`, only the members whose value lies between them."""
    members = list(cast(type[Enum], field.type_))
    if field.min is not None:
        members = [m for m in members if m.value >= field.min]
    if field.max is not None:
        members = [m for m in members if m.value <= field.max]
    return {m: getattr(m, 'label', None) or generate_label(m.name) for m in members}


class Select(Control):
    widget = Widget.select

    def build(self) -> None:
        options = enum_options(self.field)
        self.select = self.named(ui.select(options=options, value=self.shown))
        self.fit(self.select, list(options.values()))     # its longest option, as a native select
        if not self.locked:
            self.select.on_value_change(lambda e: self.commit(e.value))

    def show(self, value: Any) -> None:
        self.select.set_value(value)


class TextSelect(Control):
    """A select over the current list of another field (``options``); binds both, always."""
    widget = Widget.text_select

    def build(self) -> None:
        self.options_field = self.field.options
        self.options = list(getattr(self.settings, self.options_field.name)) if self.options_field else []
        self.select = self.named(ui.select(options=self.options,
                                           value=self.shown if self.shown in self.options else None))
        self.fit(self.select, list(map(str, self.options)))
        if not self.locked:
            def on_change(e):
                if e.value is None:     # the select clears itself when its options change; not a choice
                    return
                self.commit(e.value)
            self.select.on_value_change(on_change)

    def binds(self) -> bool:
        return True

    def refresh(self) -> None:
        if self.options_field:
            options = getattr(self.settings, self.options_field.name)
            if options != self.options:
                self.options = options
                self.select.options = options
                self.fit(self.select, list(map(str, options)))
                self.select.update()
                self.show(self.value())     # re-apply the value the new options may have cleared
        super().refresh()

    def show(self, value: Any) -> None:
        self.select.set_value(value if value in self.options else None)


def path_level(paths: list[str], prefix: str) -> dict[str, str]:
    """The entries one level below `prefix` ('' for the top, else ending in a dot), in the order the paths
    come: a step as its prefix one level deeper (`'depth_mask.'`), a texture as its whole path
    (`'output.depth'`), each with its label, the level's name; a step's label ends in ' ›'."""
    level: dict[str, str] = {}
    for path in paths:
        if not path.startswith(prefix) or path == prefix:
            continue
        name, _, rest = path[len(prefix):].partition('.')
        key: str = f"{prefix}{name}." if rest else path
        level.setdefault(key, f"{name} ›" if rest else name)
    return level


def path_step(path: str) -> str:
    """The step a path lies in, its prefix up to its last dot with the dot; '' for a path at the top."""
    head, dot, _ = path.rpartition('.')
    return f"{head}{dot}" if dot else ''


def path_label(path: str) -> str:
    """A path as the path select's box shows it: its levels joined by ' › '."""
    return path.replace('.', ' › ') if path else '—'


class PathSelect(Control):
    """A dotted path from the current list of another field (``options``), picked in one nested list: a box like a
    select's showing the path and opening a list of its top level, steps and paths side by side. A step expands in
    place, its level underneath in an inner box (``poser-box``), as the nested panels do; the list opens with the
    shown path's steps expanded and the path marked. A pick writes the field and the list stays open; it closes on a
    click outside or on Escape. Binds both, always."""
    widget = Widget.path_select

    def build(self) -> None:
        self.options_field = self.field.options
        self.paths: list[str] = list(getattr(self.settings, self.options_field.name)) if self.options_field else []
        self.items: dict[str, ui.item] = {}         # the list's paths, as filled last
        # A box like a select's; the input only shows the path, typing does nothing
        self.path_box = self.named(ui.input(value=path_label(self.shown)), lock=self.lock(readonly=False)).props("readonly")
        self.path_box.classes("cursor-pointer")
        with self.path_box.add_slot("append"):
            ui.icon("arrow_drop_down").classes("poser-icon")
        self.fit(self.path_box, list(map(path_label, self.paths)))
        if self.locked:
            return
        with self.path_box:
            # no focus taken or given back: a focus on the box would scroll the page back to it when the list closes
            self.menu = ui.menu().props('anchor="bottom left" self="top left" no-focus no-refocus')
        self.menu.on('before-show', lambda _: self._fill())

    def _fill(self) -> None:
        """The levels, from the paths as they are now."""
        self.menu.clear()
        self.items = {}
        with self.menu, ui.column().classes("gap-1 p-1 min-w-48 poser-box"):
            self._level('', 0)

    def _level(self, prefix: str, depth: int) -> None:
        for key, label in path_level(self.paths, prefix).items():
            if key.endswith('.'):
                step = ui.expansion(label.removesuffix(' ›'), value=self.shown.startswith(key)).props(
                    "duration=0 dense dense-toggle").classes("w-full poser-box")
                with step, ui.column().classes("gap-0 w-full"):
                    self._level(key, depth + 1)
            else:
                item = ui.item(label, on_click=lambda _, k=key: self.commit(k)).props('clickable dense').classes("w-full rounded")
                if key == self.shown:
                    item.props('active')
                self.items[key] = item

    def binds(self) -> bool:
        return True

    def refresh(self) -> None:
        if self.options_field:
            paths: list[str] = list(getattr(self.settings, self.options_field.name))
            if paths != self.paths:
                self.paths = paths      # the menu takes them when it opens
                self.fit(self.path_box, list(map(path_label, paths)))
                self.path_box.update()
        super().refresh()

    def show(self, value: Any) -> None:
        self.path_box.set_value(path_label(value))
        for key, item in self.items.items():
            if key == value:
                item.props('active')
            else:
                item.props(remove='active')


class Radio(Control):
    """Segments side by side, white text with no outline; the chosen one is filled in the group's hue."""
    widget = Widget.radio
    natural = True

    def build(self) -> None:
        options = enum_options(self.field)
        with self.box("poser-radio"):
            self.toggle = ui.toggle(options=options, value=self.shown).props(
                "dense unelevated no-caps toggle-color=primary" + self.lock())
        if not self.locked:
            self.toggle.on_value_change(lambda e: self.commit(e.value))

    def show(self, value: Any) -> None:
        self.toggle.set_value(value)


# -- string controls -----------------------------------------------------------

class Input(Control):
    widget = Widget.input

    def build(self) -> None:
        self.input = self.fit(self.named(ui.input(value=self.shown)), [str(self.shown)])
        if not self.locked:
            _commit_typed(self.input, self.commit)

    def show(self, value: Any) -> None:
        self.input.set_value(value)


class IpField(Control):
    """A text input that only commits a dotted IPv4 address."""
    widget = Widget.ip_field

    @staticmethod
    def is_valid(v: str) -> bool:
        parts = v.split(".")
        return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)

    def build(self) -> None:
        self.input = self.fit(self.named(ui.input(value=self.shown, validation={"": self.is_valid})),
                              ["000.000.000.000"])
        if not self.locked:
            _commit_typed(self.input, lambda val: self.commit(val) if self.is_valid(val) else None)

    def show(self, value: Any) -> None:
        self.input.set_value(value)


class NumberField(Control):
    """A text input for a number, validated against the field's type and range."""
    widget = Widget.number_field

    def is_valid(self, v: str) -> bool:
        try:
            n = self.field.type_(v)
        except (ValueError, TypeError):
            return False
        if self.field.min is not None and n < self.field.min:
            return False
        if self.field.max is not None and n > self.field.max:
            return False
        return True

    def build(self) -> None:
        self.input = self.fit(self.named(ui.input(value=str(self.shown), validation={"": self.is_valid})),
                              [str(self.shown)])
        if not self.locked:
            _commit_typed(self.input, lambda val: self.commit(self.field.type_(val)) if self.is_valid(val) else None)

    def show(self, value: Any) -> None:
        self.input.set_value(str(value))


class Textarea(Control):
    """A text over two rows of the grid, its name at the top left."""
    widget = Widget.textarea

    def build(self) -> None:
        self.textarea = self.named(ui.textarea(value=self.shown)).classes("poser-textarea")
        if not self.locked:
            # Enter inserts a newline in a textarea, so commit on focus-out / change only.
            _commit_typed(self.textarea, self.commit, on_enter=False)

    def show(self, value: Any) -> None:
        self.textarea.set_value(value)


# -- color controls ------------------------------------------------------------

def _hex(value: Any) -> str:
    return value.to_hex() if isinstance(value, Color) else '#000000'     # a color field's own value


def _swatch(element: ui.element, hex_val: str) -> None:
    """Show *hex_val* in the chip of *element*, a color input."""
    element.style(f"--poser-swatch: {hex_val}")


class ColorControl(Control):
    """A color: its chip, which opens the picker, and its code."""
    widget = Widget.color

    def build(self) -> None:
        hex_val = _hex(self.shown)
        self.input = self.fit(self.named(ui.color_input(value=hex_val)).classes("poser-color"), ["#000000"])     # a color field's own value
        _swatch(self.input, hex_val)
        if self.locked:
            self.input.button.disable()  # readonly does not block the picker button
        else:
            def on_change(e):
                if e.value:
                    c = Color.from_hex(e.value)
                    self.commit(Color(c.r, c.g, c.b, 1.0))
            self.input.on_value_change(on_change)

    def show(self, value: Any) -> None:
        hex_val = _hex(value)
        self.input.set_value(hex_val)
        _swatch(self.input, hex_val)


class ColorAlpha(Control):
    """A color's chip and code and its alpha, dragged per digit, behind one value."""
    widget = Widget.color_alpha
    natural = True

    def build(self) -> None:
        hex_val = _hex(self.shown)
        with self.box():
            self.input = ui.color_input(value=hex_val).props(
                "dense borderless hide-bottom-space input-class=text-right" + self.lock()).classes("poser-color")
            ui.label("a").classes("poser-field-name")
            self.alpha = DragNumber(self.shown.a if isinstance(self.shown, Color) else 1.0, min=0.0, max=1.0,
                                    step=0.01, decimals=2, readonly=self.locked)
        _swatch(self.input, hex_val)
        if self.locked:
            self.input.button.disable()  # readonly does not block the picker button
            return

        def on_color_change(e):
            if e.value:
                c = Color.from_hex(e.value)
                cur = self.value()
                self.commit(Color(c.r, c.g, c.b, cur.a if isinstance(cur, Color) else 1.0))
        self.input.on_value_change(on_color_change)

        def commit_alpha(val):
            if val is not None:
                cur = self.value()
                self.commit(Color(cur.r, cur.g, cur.b, float(val)))
        self.alpha.on_change(commit_alpha)

    def show(self, value: Any) -> None:
        if isinstance(value, Color):
            self.input.set_value(value.to_hex())
            _swatch(self.input, value.to_hex())
            self.alpha.set_value(value.a)


# -- list controls -------------------------------------------------------------

TITLE_ROW: int = 40     # px, a list's title row, the height of every box
ROW: int = 32           # px, a list's row
GRID_ROW: int = 40      # px, a row of a group's grid
GUTTER: int = 8         # px between two rows of the grid, as panel.css has it


def whole_rows(height: int) -> int:
    """The height of the whole grid rows a box of *height* px takes: n rows and the gutters between them."""
    rows: int = max(1, math.ceil((height + GUTTER) / (GRID_ROW + GUTTER)))
    return rows * (GRID_ROW + GUTTER) - GUTTER


class ListFold(NamedTuple):
    """Whether a list starts open and who hears its folds: the page keeps a list's fold state as a group's."""
    open: bool
    on_fold: Callable[[bool], None]


class ListBox:
    """A list's box, built in the current slot: a title row with a bare white fold arrow before the grey name, then
    the rows in `rows`; folded, the title row alone. Open, the box is padded to whole grid rows (`pad`)."""

    def __init__(self, control: Control | None, fold: ListFold | None, *, title: Callable[[], None] | None = None) -> None:
        self.on_fold: Callable[[bool], None] | None = fold.on_fold if fold is not None else None
        self.element: ui.element = ui.element("div").classes("poser-list")
        with self.element:
            with ui.row().classes("poser-list-title no-wrap") as row:
                ui.icon("arrow_right").classes("poser-icon poser-fold-arrow")
                if title is not None:
                    title()
                elif control is not None:
                    control.title(classes="truncate")
            row.on("click", self.toggle)
            self.rows: ui.column = ui.column().classes("poser-list-rows")
        self.is_open: bool = fold.open if fold is not None else True
        self._show()

    def toggle(self) -> None:
        self.is_open = not self.is_open
        self._show()
        if self.on_fold is not None:
            self.on_fold(self.is_open)

    def _show(self) -> None:
        if self.is_open:
            self.element.classes(remove="poser-list--folded")
        else:
            self.element.classes(add="poser-list--folded")

    def pad(self, count: int) -> None:
        """Pad the open box of *count* rows to whole grid rows."""
        self.element.style(f"--poser-list-height: {whole_rows(TITLE_ROW + count * ROW + GUTTER)}px")


def grip() -> ui.icon:
    """A row's drag handle, a bare white icon at its right; a click on it does nothing else."""
    handle = ui.icon("drag_handle").classes("poser-icon poser-grip")
    handle.on("click.stop", lambda: None)
    return handle


def sortable(rows: ui.column, on_move: Callable[[int, int], None], group: str | None = None,
             on_carry: Callable[[int, int, int], None] | None = None) -> None:
    """Make *rows* reorderable by dragging a row's drag handle: the dragged row is held in the group's hue and an empty
    row shows where it lands; *on_move* hears the old and the new index. With *group*, the rows also take a drop from
    a chip row or another list of that SortableJS group (`ChipRow`); with *on_carry* a row also leaves for another
    list of the group, and *on_carry* hears its old index, the list's container id and its new index there."""

    def ended(event: SortableEventArguments) -> None:
        if on_carry is not None and event.target is not rows:
            on_carry(event.old_index, event.target.id, event.new_index)
        else:
            on_move(event.old_index, event.new_index)

    rows.make_sortable(handle=".poser-grip", animation=0, ghost_class="poser-row-ghost",
                       group={"name": group, "pull": on_carry is not None, "put": True} if group is not None else None,
                       options={"forceFallback": True, "fallbackClass": "poser-row-held", "fallbackOnBody": True},
                       on_end=ended)


class SortableList(Control):
    """A list of enum members as rows: checkboxes pick them, the drag handle orders them.

    The rows are rebuilt from the control's own order on every change, since the order of the
    inactive members is more than the field's value and would be lost in a rebuild from it.
    """
    widget = None
    with_checkboxes: ClassVar[bool] = True
    with_order: ClassVar[bool] = True

    def __init__(self, settings: BaseSettings, name: str, field: Field, fold: ListFold | None = None) -> None:
        self.fold: ListFold | None = fold
        super().__init__(settings, name, field)

    def build(self) -> None:
        enum_type = _enum_type(self.field)
        assert enum_type is not None    # control_class sends any other field to Fallback
        self.members = list(enum_type)
        self.list = ListBox(self, self.fold)
        self.container = self.list.rows
        if self.with_order and not self.locked:
            sortable(self.container, self._moved)
        self._take(self.shown)
        self._rebuild()

    def _take(self, value: list) -> None:
        """Set the order and the active set from a field value."""
        self.active = set(value) if self.with_checkboxes else set(self.members)
        if self.with_checkboxes and self.with_order:
            # Playlist: active first, then inactive
            self.order = list(value) + [m for m in self.members if m not in self.active]
        elif self.with_checkboxes:
            # Checklist: stable enum order, no reordering
            self.order = list(self.members)
        else:
            # Order-only: all members always active, ordered as in value
            self.order = list(value)

    def _rebuild(self) -> None:
        self.container.clear()
        with self.container:
            for member in self.order:
                with ui.row().classes("poser-list-row no-wrap"):
                    if self.with_checkboxes:
                        box = ui.checkbox(value=member in self.active,
                                          on_change=lambda e, m=member: self._check(m, bool(e.value))).props(
                            "dense" + self.lock(readonly=False))
                        box.classes("poser-check")
                    ui.label(member_label(member)).classes("poser-item")
                    if self.with_order and not self.locked:
                        grip()
        self.list.pad(len(self.order))

    def _check(self, member: Enum, active: bool) -> None:
        if active:
            self.active.add(member)
        else:
            self.active.discard(member)
        self._apply()

    def _moved(self, old: int, new: int) -> None:
        """A row dragged from *old* to *new*."""
        if old == new or not (0 <= old < len(self.order) and 0 <= new < len(self.order)):
            return
        self.order.insert(new, self.order.pop(old))
        self._apply()

    def _apply(self) -> None:
        if self.with_checkboxes and self.with_order:
            # Playlist: active items first in their order, then the inactive in the enum's, so one taken out goes
            # back to its place
            self.order = [m for m in self.order if m in self.active] + [m for m in self.members if m not in self.active]
        self.commit([m for m in self.order if m in self.active])

    def commit(self, value: Any) -> None:
        """Write the value and rebuild from the control's own order, inactive members included."""
        self.write(value)
        self._rebuild()

    def show(self, value: Any) -> None:
        self._take(value)
        self._rebuild()


class Checklist(SortableList):
    widget = Widget.checklist
    with_order = False


class Playlist(SortableList):
    widget = Widget.playlist


class Order(SortableList):
    widget = Widget.order
    with_checkboxes = False


class NumberList(Control):
    """A fixed-length list of numbers, a row per item with its index and its value, dragged per digit."""
    widget = Widget.number_list

    def __init__(self, settings: BaseSettings, name: str, field: Field, fold: ListFold | None = None) -> None:
        self.fold: ListFold | None = fold
        super().__init__(settings, name, field)

    def build(self) -> None:
        args = get_args(self.field.type_)
        self.elem_type = args[0] if args else float
        step = self.field.step if self.field.step is not None else (1 if self.elem_type is int else 0.01)
        decimals: int = 0 if self.elem_type is int else 2
        self.numbers: list[DragNumber] = []
        self.list = ListBox(self, self.fold)
        with self.list.rows:
            for i, v in enumerate(self.shown):
                with ui.row().classes("poser-list-row no-wrap"):
                    ui.label(str(i)).classes("poser-field-name")
                    number = DragNumber(v, min=self.field.min, max=self.field.max, step=step, decimals=decimals,
                                        readonly=self.locked)
                    self.numbers.append(number)
                    if not self.locked:
                        number.on_change(lambda val, i=i: self._commit_item(i, val))
        self.list.pad(len(self.shown))

    def _commit_item(self, index: int, val) -> None:
        if val is None:
            return
        values = self.value()
        values[index] = self.elem_type(val)
        self.commit(values)

    def show(self, value: Any) -> None:
        for number, v in zip(self.numbers, value):
            number.set_value(v)


class SwitchList(Control):
    """A switch per item of a list of bools, a row per item labeled with its index."""
    widget = Widget.switch_list

    def __init__(self, settings: BaseSettings, name: str, field: Field, fold: ListFold | None = None) -> None:
        self.fold: ListFold | None = fold
        super().__init__(settings, name, field)

    def build(self) -> None:
        self.list = ListBox(self, self.fold)
        self.container = self.list.rows
        self._rebuild(self.shown)

    def _rebuild(self, value: list[bool]) -> None:
        self.container.clear()
        self.switches: list[ui.switch] = []
        with self.container:
            for index, on in enumerate(value):
                with ui.row().classes("poser-list-row no-wrap"):
                    ui.label(str(index)).classes("poser-item")
                    switch = ui.switch(value=on).props("dense" + self.lock(readonly=False))
                    self.switches.append(switch)
                    if not self.locked:
                        switch.on_value_change(lambda e, index=index: self._commit_item(index, bool(e.value)))
        self.list.pad(len(value))

    def _commit_item(self, index: int, on: bool) -> None:
        values = self.value()
        if index < len(values):
            values[index] = on
            self.commit(values)

    def show(self, value: Any) -> None:
        if len(value) != len(self.switches):
            self._rebuild(value)
            return
        for switch, on in zip(self.switches, value):
            switch.set_value(on)


class Bound(Protocol):
    """What a client's page binds to the mirror: a control, or a layer list; the page unbinds it when the client is
    gone."""

    def unbind(self) -> None: ...


class Foldable(Protocol):
    """What opens and folds: a layer's row or a group; the expand/collapse-all buttons hold them."""

    @property
    def is_open(self) -> bool: ...

    @property
    def is_deleted(self) -> bool: ...

    def open(self) -> Any: ...

    def close(self) -> Any: ...


def group_classes(depth: int) -> str:
    """A group box's classes: its fill by its *depth*, the last of `GROUP_DEPTHS` for any deeper."""
    return f"poser-group poser-group--depth-{min(depth, GROUP_DEPTHS - 1)}"


def expand_all(on_all: Callable[[], None]) -> ui.icon:
    """The expand/collapse-all icon: a bare white icon; a click on it opens or folds every group inside and does not
    fold what it sits in."""
    icon = ui.icon("unfold_more").classes("poser-icon poser-expand-all").tooltip("Expand / Collapse All")
    icon.on("click.stop", on_all)
    return icon


class GroupBox:
    """A group box, built in the current slot: a thin edge with its fold arrow and white title in the top line (HTML's
    `fieldset` and `legend`), its edge grey and its fill a step lighter at each *depth* from its container, up to
    `GROUP_DEPTHS`. With `on_highlight`, a highlighter icon at the title row's right picks its *highlight*, a hue in its
    edge and tint and in the controls inside it, or none; `on_highlight` is told each pick. Folded, its top line
    alone. `on_fold` is told each open and fold; `on_all`, when
    given, gets an icon at the title row's right that opens or folds every group inside; `body` is where its content
    goes."""

    def __init__(self, label: str, *, open: bool = False, description: str = "", depth: int = 0,
                 highlight: Highlight | None = None, on_highlight: Callable[[Highlight | None], None] | None = None,
                 on_fold: Callable[[bool], None] | None = None,
                 on_all: Callable[[], None] | None = None) -> None:
        self.on_fold: Callable[[bool], None] | None = on_fold
        self.element: ui.element = ui.element("fieldset").classes(group_classes(depth))
        with self.element:
            with ui.element("legend").classes("poser-group-legend") as legend:
                self.arrow: ui.icon = ui.icon("arrow_right").classes("poser-icon poser-fold-arrow")
                self.title: ui.label = ui.label(label)
                if description:
                    self.title.tooltip(description)
                ui.element("span").classes("poser-group-edge")
                if on_highlight is not None:
                    self._highlighter()
                if on_all is not None:
                    expand_all(on_all)
            legend.on("click", self.toggle)
            self.body: ui.column = ui.column().classes("poser-group-body w-full")
        self.is_open: bool = open
        self.highlight: Highlight | None = None
        self.on_highlight: Callable[[Highlight | None], None] | None = None
        self.set_highlight(highlight)
        self.on_highlight = on_highlight
        self._show()

    def _highlighter(self) -> None:
        """The highlighter icon and its menu: a swatch per hue, and none; a click on the icon does not fold the group."""
        with ui.icon("sym_o_ink_highlighter").classes("poser-icon").tooltip("Highlight") as icon:
            with ui.menu() as menu:
                for highlight in [*Highlight, None]:
                    with ui.menu_item(on_click=lambda _, h=highlight: (menu.close(), self.set_highlight(h))).props(
                            "dense").classes("poser-swatch-item"):
                        swatch = ui.icon("circle" if highlight is not None else "block").classes("poser-swatch")
                        if highlight is not None:
                            swatch.classes(highlight.css)
                        ui.label(generate_label(highlight.name.lower()) if highlight is not None else "None")
        icon.on("click.stop", lambda: None)

    def set_highlight(self, highlight: Highlight | None) -> None:
        """Give the group *highlight*'s hue, or none."""
        for other in Highlight:
            self.element.classes(remove=other.css)
        if highlight is not None:
            self.element.classes(add=highlight.css)
        changed: bool = highlight != self.highlight
        self.highlight = highlight
        if changed and self.on_highlight is not None:
            self.on_highlight(highlight)

    @property
    def is_deleted(self) -> bool:
        return self.element.is_deleted

    def open(self) -> None:
        self._set(True)

    def close(self) -> None:
        self._set(False)

    def toggle(self) -> None:
        self._set(not self.is_open)

    def _set(self, open: bool) -> None:
        if open == self.is_open:
            return
        self.is_open = open
        self._show()
        if self.on_fold is not None:
            self.on_fold(open)

    def _show(self) -> None:
        if self.is_open:
            self.element.classes(remove="poser-group--folded")
        else:
            self.element.classes(add="poser-group--folded")


class LayerRow:
    """A layer's row of a layer list, built in the current slot: its name, then what `header` builds (its settings
    icon, its remove and its drag handle)."""

    def __init__(self, label: str, header: Callable[[], None]) -> None:
        self.element: ui.element = ui.element("div").classes("poser-layer")
        with self.element:
            with ui.row().classes("poser-list-row poser-layer-row no-wrap"):
                self.title: ui.label = ui.label(label).classes("poser-item")
                header()

    @property
    def is_deleted(self) -> bool:
        return self.element.is_deleted


CardBuilder = Callable[[str, BaseSettings | None, Callable[[], None], list[Bound]], None]
"""The page's row of a settings instance in a layer list, built in the current slot: its name, the instance, what
builds the rest of its header, and the list that collects its bound controls. Without an instance it is the row alone
(`LayerRow`)."""


class Layers(NamedTuple):
    """What a layer list shows in its rows: the group of the layers' settings, a child per enum member, named after it
    in lower case, and the page's row builder."""
    settings: BaseSettings
    build_card: CardBuilder


class ListSource(NamedTuple):
    """A layer list's field: its settings instance and its name; with *label* its title, else the field's, and with
    *switch* the name of a bool field of the same instance switched at the title's right."""
    settings: BaseSettings
    name: str
    label: str | None = None
    switch: str | None = None


class SlotLayerLists:
    """The layer lists of one settings instance, its fields or its groups of a switch and one list
    (`ListSource`), and their chip row (`ChipRow`): a chip per kind of their enum's
    members, in the enum's order, where a member's `kind` names its kind and a member without one is a kind of its
    own; the members of a kind are its slots, each with its own settings. A chip dragged into a list, or a kind picked
    in a list's add menu, adds the kind's first slot that is in no list; a kind with no slot free shows its chip dim,
    and it does not drag. A kind without settings in *layers* (Final) takes no slot: it goes in any list that does not
    hold it yet, and its chip never dims. The first list always shows, then each list that holds a member, then the first empty list
    as one row that takes a new layer (`SlotLayerList.show_use`); the other empty lists are hidden."""

    def __init__(self, sources: list[ListSource], layers: Layers | None = None) -> None:
        self.sources: list[ListSource] = sources
        enum_type = _enum_type(sources[0].settings.fields[sources[0].name])
        assert enum_type is not None    # control_class sends any other field to Fallback
        self.kinds: dict[str, list[Enum]] = {}      # each kind's slots, in the enum's order
        self.labels: dict[str, str] = {}            # each kind's text
        self.everywhere: set[str] = set()           # the kinds without settings, which take no slot
        for member in enum_type:
            kind = getattr(member, "kind", None)
            key: str = kind.name if isinstance(kind, Enum) else member.name
            self.kinds.setdefault(key, []).append(member)
            self.labels.setdefault(key, member_label(kind if isinstance(kind, Enum) else member))
            if layers is not None and member.name.lower() not in layers.settings.children:
                self.everywhere.add(key)
        self.group: str = f"poser-layers-{id(self)}"    # the SortableJS group of the chip row and the lists
        self.lists: list[SlotLayerList] = []
        self.chips: dict[str, ui.element] = {}

    def free(self, kind: str, target: SlotLayerList | None = None) -> Enum | None:
        """The kind's first slot that is in no list; None when every slot is in one. A kind without settings is free
        for any list but one that holds it, *target*."""
        if kind in self.everywhere:
            member: Enum = self.kinds[kind][0]
            return None if target is not None and member in target.order else member
        used: set[Enum] = {member for source in self.sources for member in getattr(source.settings, source.name)}
        return next((member for member in self.kinds.get(kind, []) if member not in used), None)

    def source(self, settings: BaseSettings, name: str) -> ListSource:
        """The source of the list of *settings*' field *name*; the field alone when it is none of them."""
        return next((source for source in self.sources if source.settings is settings and source.name == name),
                    ListSource(settings, name))

    def free_kinds(self, target: SlotLayerList | None = None) -> list[str]:
        """The kinds with a slot free for *target*, or for some list, in the enum's order."""
        return [kind for kind in self.kinds if self.free(kind, target) is not None]

    def build_chips(self) -> None:
        """The chip row, in the current slot."""
        with ChipRow(self.group).classes("poser-layer-chips").on_drop(self._dropped):
            for kind in self.kinds:
                with ui.element("div").classes("poser-layer-chip").props(f'data-kind="{kind}"') as chip:
                    ui.label(self.labels[kind])
                    ui.icon("drag_handle").classes("poser-icon")
                self.chips[kind] = chip
        self.changed()

    def changed(self) -> None:
        """A list changed: the chips dim or light by their free slots, each list's add menu follows, and the lists in
        use show, with the first empty one as the new list."""
        free: set[str] = set() if self.sources[0].settings.inactive else set(self.free_kinds())
        for kind, chip in self.chips.items():
            chip.classes(remove="poser-off") if kind in free else chip.classes(add="poser-off")
        new_shown: bool = False
        for index, layer_list in enumerate(self.lists):
            layer_list._show_free()
            used: bool = index == 0 or bool(layer_list.order)
            layer_list.show_use(new=not used and not new_shown, hidden=not used and new_shown)
            new_shown = new_shown or not used

    def _dropped(self, kind: str, list_id: int, index: int) -> None:
        target: SlotLayerList | None = next((layer_list for layer_list in self.lists if layer_list.container.id == list_id),
                                        None)
        if target is not None and not target.locked:
            target.insert(kind, index)


class SlotLayerList(SortableList):
    """A list of an enum's members as layers under its title, in draw order: the bottom first, each row the layer's
    row (`LayerRow`) with its remove and its drag handle; at the title row's right an add icon whose menu holds the
    kinds with a slot free (`SlotLayerLists`), and adds its slot at the end, on top. A title "<name> · <note>" shows the note in
    grey. A removed member keeps its settings. A member without settings, or every member without `layers`, is its
    row alone."""
    widget = Widget.layer_list
    with_checkboxes = False

    def __init__(self, settings: BaseSettings, name: str, field: Field, layers: Layers | None,
                 fold: ListFold | None = None, lists: SlotLayerLists | None = None) -> None:
        self.layers: Layers | None = layers
        self.lists: SlotLayerLists = lists if lists is not None else SlotLayerLists([ListSource(settings, name)], layers)
        self.lists.lists.append(self)
        self.source: ListSource = self.lists.source(settings, name)
        self.switch: TitleSwitch | None = None      # the switch at the title's right
        self.card_controls: list[Bound] = []      # the bound controls of the rows' layers
        self.rows: list[Enum] = []                  # the members the rows were built for
        super().__init__(settings, name, field, fold)

    def build(self) -> None:
        enum_type = _enum_type(self.field)
        assert enum_type is not None    # control_class sends any other field to Fallback
        self.members = list(enum_type)
        if self.source.label is not None:
            self.label = self.source.label
        self.list = ListBox(self, self.fold, title=self._title)
        self.container = self.list.rows
        if not self.locked:
            sortable(self.container, self._moved, group=self.lists.group, on_carry=self._carried)
        self._take(self.shown)
        self._rebuild()
        self.lists.changed()

    def _title(self) -> None:
        """The title row's name and note, and at its right the add icon with its menu; a click on the icon does not
        fold the list. As the new list it reads "New <name>" with a hint, its number left out."""
        name, _, note = self.label.partition(" · ")
        with ui.row().classes("items-baseline gap-1 no-wrap"):
            self.title_label = self.tooltip(ui.label(name).classes("poser-list-name"))
            if note:
                ui.label(f"· {note}").classes("poser-field-name poser-list-note")
            ui.label(f"New {name.rstrip('0123456789 ').lower()}").classes("poser-list-new-name")
            ui.label("· drag new layer here").classes("poser-field-name poser-list-new-hint")
        ui.space()
        if self.source.switch is not None:
            self.switch = TitleSwitch(self.settings, self.source.switch, self.settings.fields[self.source.switch])
        with ui.icon("o_add").classes("poser-icon poser-list-add") as self.add:
            ui.tooltip("Add a layer")
            self.menu = ui.menu()
        self.add.on("click.stop", lambda: None)

    def _rebuild(self) -> None:
        """A row per member of the list, the layer's row with its settings; one without settings is its row alone."""
        unbind_all(self.card_controls)
        self.container.clear()
        self.rows = list(self.order)
        with self.container:
            for index, member in enumerate(self.order):
                buttons: Callable[[], None] = lambda index=index: self._buttons(index)
                if self.layers is None:
                    LayerRow(member_label(member), buttons)
                    continue
                key: str = member.name.lower()
                self.layers.build_card(key, self.layers.settings.children.get(key), buttons, self.card_controls)
        self.list.pad(len(self.order))

    def _buttons(self, index: int) -> None:
        """A row's remove and its drag handle; a click on one does not unfold the row."""
        if self.locked:
            return
        remove = ui.icon("close").classes("poser-icon").tooltip("Remove")
        remove.on("click.stop", lambda: self._remove(index))
        grip()

    def _remove(self, index: int) -> None:
        del self.order[index]
        self._apply()

    def _carried(self, index: int, list_id: int, new: int) -> None:
        """Its row at *index* dragged into the list with container *list_id*, at *new*: the layer moves there, or only
        leaves this list when that one holds it already; a locked or unknown list takes nothing and both rebuild."""
        target: SlotLayerList | None = next((other for other in self.lists.lists if other.container.id == list_id), None)
        if target is None or target.locked or not 0 <= index < len(self.order):
            self._rebuild()
            if target is not None:
                target._rebuild()
            return
        member: Enum = self.order.pop(index)
        if member not in target.order:
            target.order.insert(min(max(new, 0), len(target.order)), member)
        self._apply()
        target._apply()

    def insert(self, kind: str, index: int) -> None:
        """The kind's first free slot at *index*, the end when *index* is past it; nothing when no slot is free."""
        member: Enum | None = self.lists.free(kind, self)
        if member is None:
            return
        self.order.insert(min(max(index, 0), len(self.order)), member)
        self._apply()

    def _pick(self, kind: str) -> None:
        """The kind picked in the menu: the menu closes, its free slot goes at the end, on top."""
        self.menu.close()
        self.insert(kind, len(self.order))

    def _show_free(self) -> None:
        """The kinds it can add in the add icon's menu; with none the icon is off."""
        free: list[str] = [] if self.locked else self.lists.free_kinds(self)
        self.menu.clear()
        with self.menu:
            for kind in free:
                ui.menu_item(self.lists.labels[kind], on_click=lambda _, kind=kind: self._pick(kind)).props("dense")
        if free:
            self.add.classes(remove="poser-off")
            self.menu.props(remove="no-parent-event")
        else:
            self.add.classes(add="poser-off")
            self.menu.props("no-parent-event")

    def show_use(self, *, new: bool, hidden: bool) -> None:
        """Shown as the new list, one row that takes a dropped chip or an added kind, or hidden, or as itself."""
        self.list.element.classes(add="poser-list--new") if new else self.list.element.classes(remove="poser-list--new")
        self.list.element.classes(add="poser-list--hidden") if hidden else self.list.element.classes(
            remove="poser-list--hidden")

    def commit(self, value: Any) -> None:
        self.write(value)
        self._rebuild()
        self.lists.changed()

    def show(self, value: Any) -> None:
        if value != self.rows:
            self._take(value)
            self._rebuild()
        self.lists.changed()

    def unbind(self) -> None:
        super().unbind()
        unbind_all(self.card_controls)
        if self.switch is not None:
            self.switch.unbind()
        if self in self.lists.lists:
            self.lists.lists.remove(self)


class TitleSwitch(Control):
    """A bare switch in a title row, without a box or a name; a click on it does not fold what the title folds."""

    def build(self) -> None:
        self.element = ui.switch(value=self.shown).props("dense" + self.lock(readonly=False))
        if self.description:
            with self.element:
                ui.tooltip(self.description).props('delay=500')
        self.element.on("click.stop", lambda: None)
        if not self.locked:
            self.element.on_value_change(lambda e: self.commit(bool(e.value)) if bool(e.value) != self.value() else None)

    def show(self, value: Any) -> None:
        self.element.set_value(value)


def member_label(member: Enum) -> str:
    """A member's text: its label, else its name."""
    label = getattr(member, "label", None)
    return label if isinstance(label, str) else generate_label(member.name.lower())


class GroupActivity(Control):
    """Whether a group is live, from the field its `Group.active_when` names on its parent: inactive while the field
    holds another value or the parent is inactive. It marks the group's instance (`set_inactive`) and tells
    `on_change`, which shows it; `controls` are the bound controls built inside the group, unbound with it. Builds
    nothing of its own."""

    def __init__(self, parent: BaseSettings, group: BaseSettings, active_when: tuple[str, Any],
                 on_change: Callable[[bool], None]) -> None:
        self.group: BaseSettings = group
        self.wanted: Any = active_when[1]
        self.on_change: Callable[[bool], None] = on_change
        self.controls: list[Bound] = []
        super().__init__(parent, active_when[0], parent.fields[active_when[0]])

    def build(self) -> None:
        pass

    def show(self, value: Any) -> None:
        inactive: bool = self.settings.inactive or value != self.wanted
        self.group.set_inactive(inactive)
        self.on_change(inactive)

    def unbind(self) -> None:
        super().unbind()
        unbind_all(self.controls)


def unbind_all(controls: list[Bound]) -> None:
    """End the bind of each of *controls*, and empty the list."""
    for control in controls:
        control.unbind()
    controls.clear()


class Parts(Control):
    """Numbers side by side behind one value, each with its letter, dragged per digit: a point's x and y, a rect's x,
    y, w and h, each within the field's min and max. `PARTS` names them, `parts` splits a value and `join` makes one."""
    PARTS: ClassVar[tuple[str, ...]] = ()
    natural = True

    def parts(self, value: Any) -> tuple[float, ...]:
        raise NotImplementedError

    def join(self, parts: list[float]) -> Any:
        raise NotImplementedError

    def build(self) -> None:
        self.numbers: list[DragNumber] = []
        with self.box("poser-parts"):
            for index, (letter, part) in enumerate(zip(self.PARTS, self.parts(self.shown))):
                ui.label(letter).classes("poser-field-name")
                number = DragNumber(part, min=self.field.min, max=self.field.max, step=0.001, decimals=3, readonly=self.locked)
                self.numbers.append(number)
                if not self.locked:
                    number.on_change(lambda v, index=index: self._commit_part(index, v))

    def _commit_part(self, index: int, v: float | None) -> None:
        if v is None:
            return
        parts: list[float] = list(self.parts(self.value()))
        parts[index] = float(v)
        self.commit(self.join(parts))

    def show(self, value: Any) -> None:
        for number, part in zip(self.numbers, self.parts(value)):
            number.set_value(part)


class Point2fControl(Parts):
    """A point's x and y."""
    widget = Widget.point2f
    PARTS = ("x", "y")

    def parts(self, value: Any) -> tuple[float, ...]:
        point = value if isinstance(value, Point2f) else Point2f(0.0, 0.0)
        return point.x, point.y

    def join(self, parts: list[float]) -> Any:
        return Point2f(parts[0], parts[1])


class RectControl(Parts):
    """A rect's x, y, w and h."""
    widget = Widget.rect
    PARTS = ("x", "y", "w", "h")

    def parts(self, value: Any) -> tuple[float, ...]:
        rect = value if isinstance(value, Rect) else Rect(0.0, 0.0, 0.0, 0.0)
        return rect.x, rect.y, rect.width, rect.height

    def join(self, parts: list[float]) -> Any:
        return Rect(parts[0], parts[1], parts[2], parts[3])


# -- the controls no Widget names ----------------------------------------------

class Fallback(Control):
    """A read-only text for a type without a control of its own."""
    widget = Widget.default
    natural = True

    def build(self) -> None:
        with self.box():
            self.text = ui.label(str(self.shown)).classes("poser-value")

    def show(self, value: Any) -> None:
        self.text.set_text(str(value))


class InitField(Control):
    """An init-only field as its name and value, dim: it cannot change, so it binds nothing."""
    natural = True

    def build(self) -> None:
        with self.box():
            ui.label(str(self.shown)).classes("poser-value")

    def show(self, value: Any) -> None:
        pass

    def binds(self) -> bool:
        return False


class PinnedReadout(Control):
    """A read-only pinned field as one compact chip, "<Label> <value> <unit>", always bound; with `cam_id`,
    "<Label> <cam_id> <value>". Milliseconds are whole."""

    def __init__(self, settings: BaseSettings, name: str, field: Field, cam_id: str | None = None) -> None:
        self._cam_id: str | None = cam_id
        super().__init__(settings, name, field)

    def build(self) -> None:
        self.unit = f" {self.field.unit}" if self.field.unit else ""
        self.chip = self.tooltip(ui.label(self._text(self.shown)).classes("poser-readout poser-chip"))

    def _text(self, value: Any) -> str:
        shown: Any = round(value, 0) if isinstance(value, float) and self.field.unit == "ms" else value
        label: str = self.label if self._cam_id is None else f"{self.label} {self._cam_id}"
        return f"{label} {format_readout(shown)}{self.unit}"

    def show(self, value: Any) -> None:
        self.chip.set_text(self._text(value))

    def binds(self) -> bool:
        return True


# -- the page's entry points -----------------------------------------------------

def control_class(field: Field) -> type[Control]:
    """The class for a field's resolved Widget; a list of anything but an Enum gets the fallback."""
    cls = CONTROLS.get(Widget.resolve(field), Fallback)
    if issubclass(cls, SortableList) and _enum_type(field) is None:
        return Fallback
    return cls


LISTS: tuple[type[Control], ...] = (SortableList, NumberList, SwitchList)     # the controls that are lists, which fold


def build_control(settings: BaseSettings, name: str, field: Field, layers: Layers | None = None,
                  fold: ListFold | None = None, lists: SlotLayerLists | None = None) -> Control:
    """Build the control of one field in the current slot; `layers` are what a layer list shows in its rows, `lists`
    the layer lists of its settings instance, `fold` whether a list starts open and who hears its folds."""
    cls = control_class(field)
    if issubclass(cls, SlotLayerList):
        return cls(settings, name, field, layers, fold, lists)
    if issubclass(cls, LISTS):
        return cast(Callable[..., Control], cls)(settings, name, field, fold)
    return cls(settings, name, field)


def column_span(field: Field) -> int:
    """The columns of the grid a field spans at least: the columns its `width` names, else its widget's (`SPANS`)."""
    if field.width is not None:
        return max(1, min(field.width, COLUMNS))
    return SPANS.get(Widget.resolve(field), 4)


def build_entry(settings: BaseSettings, name: str, field: Field, layers: Layers | None = None,
                fold: ListFold | None = None, lists: SlotLayerLists | None = None) -> Control:
    """Build one visible field of a group: the control in a div carrying the field marker (`poser-field`), the classes
    the toggles hide it by, its span in the grid (`column_span`), the mark of a control that grows
    to its natural width (`Control.natural`) and its description, which a tap on its name shows on a phone
    (`panel.showDescriptions` in static/panel.js)."""
    css = " ".join(c for c in ("poser-field", hide_css_class(field)) if c)
    widget: Widget = Widget.resolve(field)
    with ui.element("div").classes(css).style(f"--span: {column_span(field)}") as entry:
        if field.widget == Widget.button:
            control: Control = ActionButton(settings, name, field)
        elif field.access is Access.INIT:
            control = InitField(settings, name, field)
        else:
            if widget is Widget.layer_list:
                entry.classes("poser-layer-list")
            control = build_control(settings, name, field, layers, fold, lists)
    if control.natural:
        entry.props["data-fit"] = "natural"
    elif control.fits:
        entry.props["data-fit"] = "texts"
    if control.description:
        entry.props["data-description"] = control.description
    return control
