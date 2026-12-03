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

from modules.settings import BaseSettings, Field, Access, Widget
from modules.utils import Color, Point2f, Rect, Verdict

from .knob import Knob, CHANGE_THROTTLE

VALUE_DIGITS: int = 3       # the room a status badge keeps for its value
COLUMNS: int = 12           # the columns of a group's grid
GROUP_DEPTHS: int = 3       # the fills of nested group boxes, a step lighter each (panel.css); deeper ones keep the last
GROUP_HUES: int = 5         # the hues the top groups take in turn (panel.css, `poser-hue-N`)
# The columns a widget spans at least; the widgets that show a list or a line of values fill the row, a layer list
# half of it, so two sit side by side
SPANS: dict[Widget, int] = {
    Widget.switch: 2, Widget.toggle: 2, Widget.button: 1, Widget.status: 2,
    Widget.slider: 4, Widget.log_slider: 4, Widget.number: 2, Widget.knob: 2, Widget.number_field: 2,
    Widget.timeline: 12,
    Widget.select: 4, Widget.radio: 4,
    Widget.input: 4, Widget.ip_field: 4, Widget.textarea: 12, Widget.text_select: 4, Widget.path_select: 4,
    Widget.color: 3, Widget.color_alpha: 12, Widget.point2f: 12, Widget.rect: 12,
    Widget.checklist: 12, Widget.playlist: 12, Widget.order: 12, Widget.number_list: 12, Widget.switch_list: 12,
    Widget.layer_list: 6,
}

# A light's class (its filled color, panel.css) by its verdict's name: the panel's own enum is made from the description
VERDICT_CLASSES: dict[str, str] = {Verdict.GREY.name: "poser-light-unknown", Verdict.GREEN.name: "poser-light-ok",
                                   Verdict.AMBER.name: "poser-light-warning", Verdict.RED.name: "poser-light-error"}

ElementT = TypeVar('ElementT', bound=ui.element)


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
    if field.access is Access.READ:
        return "poser-feedback"
    return "poser-input"  # WRITE or READWRITE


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


def _wiring_css_class(settings: BaseSettings, name: str) -> str:
    """Return a CSS class for the field's wiring state, or empty string."""
    if settings.is_shared(name):
        return "poser-synced"
    if settings.is_share_source(name):
        return "poser-source"
    return ""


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
        self.locked = field.access is Access.READ or settings.inactive
        self.bound = self.binds()
        self.shown = self.value()
        self._writing = False
        self.fits = False       # set by `fit`: a box of the control's grows its span to fit a text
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

    def title(self, *, classes: str = "") -> ui.label:
        """A title label with the description as its hover tooltip."""
        title = ui.label(self.label).classes(f"poser-field-name {classes}")
        if self.description:
            with title:
                ui.tooltip(self.description).props('delay=500')
        return title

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
    widget = Widget.switch
    natural = True

    def build(self) -> None:
        self.element = self.tooltip(ui.switch(self.label, value=self.shown).props(
            "dense" + self.lock(readonly=False)
        ))
        if not self.locked:
            self.element.on_value_change(lambda e: self.commit(e.value))

    def show(self, value: Any) -> None:
        self.element.set_value(value)


class Status(Control):
    """Read-only light: one badge carrying the field's label in its verdict's color (`Verdict`), with OK when green, else
    WARNING; with ``options`` naming the field of its value, the label and that value.

    Both texts sit in the same grid cell and only one is visible, so the badge is always as wide as
    the longer one and does not jump in size when the value flips. A value's badge has room for the
    widest value.
    """
    widget = Widget.status
    natural = True

    def __init__(self, settings: BaseSettings, name: str, field: Field) -> None:
        self._values: list[Field] = [field.options] if field.options is not None else []
        super().__init__(settings, name, field)

    def watched(self) -> list[Field]:
        return [self.field, *self._values]

    def value(self) -> Any:
        """The verdict and the values shown."""
        return super().value(), [getattr(self.settings, field.name) for field in self._values]

    def build(self) -> None:
        if self._values:
            room: int = len(self.label) + 1 + VALUE_DIGITS
            with ui.badge(color=None).classes("poser-readout poser-light justify-center").style(
                    f"min-width: calc({room}ch + 16px); font-variant-numeric: tabular-nums") as badge:
                self.text = ui.label()
            self.badge = self.tooltip(badge)
            self.show(self.shown)
            return
        with ui.badge(color=None).classes("poser-readout poser-light").style("display: inline-grid") as badge:
            self.ok_text = ui.label(f"{self.label} OK").classes("text-center").style("grid-area: 1 / 1")
            self.warning_text = ui.label(f"{self.label} WARNING").classes("text-center").style("grid-area: 1 / 1")
        self.badge = self.tooltip(badge)
        self.show(self.shown)

    def show(self, value: Any) -> None:
        verdict, values = value
        if self._values:
            self.text.set_text(f"{self.label} {format_readout(values[0])}")
        else:
            ok: bool = verdict.name in (Verdict.GREEN.name, Verdict.GREY.name)
            shown, hidden = (self.ok_text, self.warning_text) if ok else (self.warning_text, self.ok_text)
            shown.classes(remove="invisible")
            hidden.classes(add="invisible")
        self.badge.classes(add=VERDICT_CLASSES[verdict.name],
                           remove=" ".join(c for name, c in VERDICT_CLASSES.items() if name != verdict.name))


class Toggle(Control):
    widget = Widget.toggle
    natural = True

    def build(self) -> None:
        self.button = self.tooltip(ui.button(self.label).props("dense" + self.lock(readonly=False)))
        self.button.classes("w-full")
        self.show(self.shown)
        if not self.locked:
            self.button.on_click(lambda: self.commit(not self.value()))

    def show(self, value: Any) -> None:
        if value:
            self.button.props("color=primary", remove="outline").classes(remove="poser-muted")
        else:
            self.button.props("outline", remove="color").classes(add="poser-muted")


class ActionButton(Control):
    """A button that fires the field's callbacks; it holds no value and binds nothing."""
    widget = Widget.button
    natural = True

    def build(self) -> None:
        props = "dense disable" if self.locked else "dense"
        self.button = ui.button(self.label, on_click=lambda: self.field.fire(self.settings)).props(props)
        _attach_tooltip(self.button, self.description or None)
        if self.locked:
            self.button.disable()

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
    """One bar with two handles, filling from the in handle up to the position, and the three times below.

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
        with ui.column().classes("w-full gap-0"):
            self.title()
            with ui.element("div").classes("poser-timeline w-full") as self.bar:
                self.range = ui.range(min=0.0, max=1.0, step=0.0001, value=self._handles(self.shown)).props(
                    "dense" + self.lock()).classes("w-full")
            with ui.row().classes("w-full justify-between flex-nowrap"):
                self.in_time = ui.label()
                self.head_time = ui.label()
                self.out_time = ui.label()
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


class Slider(Control):
    """A slider with a number input beside its title; the input commits typed values, clamped."""
    widget = Widget.slider

    def build(self) -> None:
        field = self.field
        assert field.min is not None and field.max is not None
        step = self.step()
        with ui.column().classes("w-full gap-1"):
            with ui.row().classes("w-full items-center justify-between flex-nowrap"):
                self.fit(self.title(classes="flex-1 truncate"), [self.label])
                self.input = ui.number(
                    value=self.shown, step=step, format=f"%.{self.decimals()}f",
                ).props(f"dense borderless data-step={step}" + self.lock()).classes("poser-slider-value")
            self.slider = ui.slider(
                min=field.min, max=field.max, step=step, value=self.shown,
            ).props("dense" + self.lock()).classes("w-full")

        # The relay between the slider and its input, not an echo guard: each one updates the
        # other, and the lock keeps that from going round.
        self._updating = False
        if self.locked:
            return

        def on_slider_change(e):
            if not self._updating:
                self._updating = True
                self.input.set_value(e.value)
                self._updating = False
        self.slider.on_value_change(on_slider_change)

        def commit_slider(val):
            if val is not None:
                self.commit(field.type_(val))
        _commit_while_dragging(self.slider, commit_slider)

        def commit_input(val):
            if self._updating or val is None:
                return
            self._updating = True
            self.commit(max(field.min, min(field.max, field.type_(val))))
            self._updating = False
        _commit_typed(self.input, commit_input)

    def show(self, value: Any) -> None:
        self.slider.set_value(value)
        self.input.set_value(value)


def log_position(value: float) -> float:
    """A log slider's position of a value: its base-10 logarithm."""
    return math.log10(value)


def log_value(position: float) -> float:
    """The value at a log slider's position, rounded to 3 significant digits."""
    return float(f"{10.0 ** position:.3g}")


def log_step(value: float) -> float:
    """The arrow step of a log slider's number input: a tenth of the value's decade."""
    return float(f"{10.0 ** (math.floor(math.log10(value)) - 1):.1g}")


class LogSlider(Control):
    """Slider over log10(min)..log10(max); the number input holds the real value."""
    widget = Widget.log_slider

    def build(self) -> None:
        field = self.field
        assert field.min is not None and field.max is not None
        with ui.column().classes("w-full gap-1"):
            with ui.row().classes("w-full items-center justify-between flex-nowrap"):
                self.fit(self.title(classes="flex-1 truncate"), [self.label])
                # HTML min is 0, not field.min: the browser steps in multiples of step counted
                # from min, so 0 keeps the values round. field.min is enforced on commit.
                self.input = ui.number(
                    value=self.shown, min=0, max=field.max,
                    step=log_step(self._clamp(self.shown)), format="%.3g",
                ).props("dense borderless" + self.lock()).classes("poser-slider-value")
            self.slider = ui.slider(
                min=log_position(field.min), max=log_position(field.max),
                step=0.01, value=log_position(self._clamp(self.shown)),
            ).props("dense" + self.lock()).classes("w-full")

        self._updating = False

        def on_input_change(e):
            # The arrow step follows the value (a tenth of its decade) on every change, not
            # only on commit: a held arrow keeps stepping in the browser without committing.
            if e.value is not None and e.value > 0:
                self.input.props(f"step={log_step(self._clamp(e.value))}")
        self.input.on_value_change(on_input_change)

        if self.locked:
            return

        def on_slider_change(e):
            if not self._updating:
                self._updating = True
                self.input.set_value(log_value(e.value))
                self._updating = False
        self.slider.on_value_change(on_slider_change)

        def commit_slider(pos):
            if pos is not None:
                self.commit(field.type_(self._clamp(log_value(pos))))
        _commit_while_dragging(self.slider, commit_slider)

        def commit_input(val):
            if self._updating or val is None:
                return
            self._updating = True
            self.commit(field.type_(self._clamp(float(f"{val:.3g}"))))
            self.slider.set_value(log_position(self.shown))
            self._updating = False
        _commit_typed(self.input, commit_input)

    def _clamp(self, v: float) -> float:
        assert self.field.min is not None and self.field.max is not None
        return max(self.field.min, min(self.field.max, v))

    def commit(self, value: Any) -> None:
        """Write the value and show it in the input only: the slider stands where the user put it,
        and the committed value's position lies between its steps."""
        self.write(value)
        self.input.set_value(self.shown)

    def show(self, value: Any) -> None:
        self._updating = True
        self.slider.set_value(log_position(self._clamp(value)))
        self.input.set_value(value)
        self._updating = False


class Number(Control):
    widget = Widget.number

    def build(self) -> None:
        self.input = self.fit(self.tooltip(ui.number(
            label=self.label, value=self.shown, step=self.step(), format=f"%.{self.decimals()}f",
        ).props(f"dense outlined data-step={self.step()}" + self.lock()).classes("w-full")), [self.label])
        if not self.locked:
            _commit_typed(self.input, lambda val: self.commit(self.field.type_(val)) if val is not None else None)

    def show(self, value: Any) -> None:
        self.input.set_value(value)


class KnobControl(Control):
    """The knob shows its own value while the user turns it; every change is answered with the
    setting's value (``commit`` shows it), so the knob never keeps a value the field refused."""
    widget = Widget.knob

    def build(self) -> None:
        field = self.field
        step = self.step()
        # The knob shows its value as it is, so a value that is not on the step's grid (a read-only
        # knob fed by the app) is shown to the step's decimals and not with a float's tail.
        self._decimals = self.decimals()
        # The title goes into the knob's caption, above the value and beside the dial.
        with Knob(
            self._rounded(self.shown),
            min=field.min if field.min is not None else 0,
            max=field.max if field.max is not None else 100,
            step=step, default=field.default, decimals=self._decimals, readonly=self.locked,
        ) as self.knob:
            self.title(classes="truncate max-w-full")
        if not self.locked:
            def on_change(val):
                if val is not None:
                    self.commit(field.type_(val))
                else:
                    self.show(self.value())
            self.knob.on_change(on_change)

    def _rounded(self, v: Any) -> Any:
        return self.field.type_(round(v, self._decimals)) if v is not None else v

    def show(self, value: Any) -> None:
        self.knob.set_value(self._rounded(value))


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
        self.select = self.tooltip(ui.select(options=options, value=self.shown, label=self.label).props(
            "dense outlined" + self.lock()
        ))
        self.select.classes("w-full")
        self.fit(self.select, [self.label, *options.values()])     # its longest option, as a native select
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
        self.select = self.tooltip(ui.select(
            options=self.options, value=self.shown if self.shown in self.options else None, label=self.label,
        ).props("dense outlined" + self.lock()))
        self.select.classes("w-full")
        self.fit(self.select, [self.label, *map(str, self.options)])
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
                self.fit(self.select, [self.label, *map(str, options)])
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
    select's, its title small inside it, showing the path and opening a list of its top level, steps and paths
    side by side. A step expands in place, its level underneath in an inner box (``poser-box``), as the
    nested panels do; the list opens with the shown path's steps expanded and the path marked. A pick writes the
    field and the list stays open; it closes on a click outside or on Escape. Binds both, always."""
    widget = Widget.path_select

    def build(self) -> None:
        self.options_field = self.field.options
        self.paths: list[str] = list(getattr(self.settings, self.options_field.name)) if self.options_field else []
        self.items: dict[str, ui.item] = {}         # the list's paths, as filled last
        # A box like a select's, its title small inside it; the input only shows the path, typing does nothing
        self.box = self.tooltip(ui.input(label=self.label, value=path_label(self.shown)).props(
            "dense outlined readonly" + self.lock(readonly=False)))
        self.box.classes("w-full cursor-pointer")
        self.fit(self.box, [self.label, *map(path_label, self.paths)])
        if self.locked:
            return
        with self.box:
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
                self.fit(self.box, [self.label, *map(path_label, paths)])
                self.box.update()
        super().refresh()

    def show(self, value: Any) -> None:
        self.box.set_value(path_label(value))
        for key, item in self.items.items():
            if key == value:
                item.props('active')
            else:
                item.props(remove='active')


class Radio(Control):
    widget = Widget.radio
    natural = True

    def build(self) -> None:
        options = enum_options(self.field)
        with ui.column().classes("gap-1"):
            self.title()
            self.toggle = ui.toggle(options=options, value=self.shown).props("dense" + self.lock())
        if not self.locked:
            self.toggle.on_value_change(lambda e: self.commit(e.value))

    def show(self, value: Any) -> None:
        self.toggle.set_value(value)


# -- string controls -----------------------------------------------------------

class Input(Control):
    widget = Widget.input

    def build(self) -> None:
        self.input = self.fit(self.tooltip(ui.input(label=self.label, value=self.shown).props(
            "dense outlined" + self.lock())), [self.label])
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
        self.input = self.fit(self.tooltip(ui.input(
            label=self.label, value=self.shown, validation={"": self.is_valid},
        ).props('dense outlined hide-bottom-space' + self.lock()).classes("w-full")), [self.label])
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
        self.input = self.fit(self.tooltip(ui.input(
            label=self.label, value=str(self.shown), validation={"": self.is_valid},
        ).props('dense outlined hide-bottom-space' + self.lock()).classes("w-full")), [self.label])
        if not self.locked:
            _commit_typed(self.input, lambda val: self.commit(self.field.type_(val)) if self.is_valid(val) else None)

    def show(self, value: Any) -> None:
        self.input.set_value(str(value))


class Textarea(Control):
    widget = Widget.textarea

    def build(self) -> None:
        self.textarea = self.tooltip(ui.textarea(label=self.label, value=self.shown).props(
            "dense outlined" + self.lock()
        ).classes("w-full"))
        if not self.locked:
            # Enter inserts a newline in a textarea, so commit on focus-out / change only.
            _commit_typed(self.textarea, self.commit, on_enter=False)

    def show(self, value: Any) -> None:
        self.textarea.set_value(value)


# -- color controls ------------------------------------------------------------

def _hex(value: Any) -> str:
    return value.to_hex() if isinstance(value, Color) else '#000000'     # a color field's own value


class ColorControl(Control):
    """A color input shown in its own color, with black or white text by its luminance."""
    widget = Widget.color

    @staticmethod
    def _style(hex_val: str) -> str:
        c = Color.from_hex(hex_val)
        luminance = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b
        text = '#000000' if luminance > 0.5 else '#ffffff'     # a color field's own value
        return f'background:{hex_val};border-radius:4px;color:{text}'

    def build(self) -> None:
        hex_val = _hex(self.shown)
        self.input = self.fit(self.tooltip(ui.color_input(label=self.label, value=hex_val).props(
            "dense outlined" + self.lock()
        ).classes("w-full").style(self._style(hex_val))), [self.label])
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
        self.input.style(self._style(hex_val))


class ColorAlpha(Control):
    """A color input and a number input for the alpha, behind one value."""
    widget = Widget.color_alpha

    def build(self) -> None:
        with ui.column().classes("w-full gap-1"):
            self.title()
            with ui.row().classes("w-full items-end gap-2 no-wrap"):
                self.input = ui.color_input(label="Color", value=_hex(self.shown)).props(
                    "dense outlined" + self.lock()
                ).classes("flex-1")
                self.alpha = ui.number(
                    label="A", value=self.shown.a if isinstance(self.shown, Color) else 1.0,
                    min=0.0, max=1.0, step=0.01, format="%.2f",
                ).props("dense outlined" + self.lock()).classes("flex-1")
        if self.locked:
            self.input.button.disable()  # readonly does not block the picker button
            return

        def on_color_change(e):
            if e.value:
                c = Color.from_hex(e.value)
                self.commit(Color(c.r, c.g, c.b, float(self.alpha.value or 1.0)))
        self.input.on_value_change(on_color_change)

        def commit_alpha(val):
            if val is not None:
                cur = self.value()
                self.commit(Color(cur.r, cur.g, cur.b, float(val)))
        _commit_typed(self.alpha, commit_alpha)

    def show(self, value: Any) -> None:
        if isinstance(value, Color):
            self.input.set_value(value.to_hex())
            self.alpha.set_value(value.a)


# -- list controls -------------------------------------------------------------

class SortableList(Control):
    """A list of enum members as rows: checkboxes pick them, arrows order them.

    The rows are rebuilt from the control's own order on every change, since the order of the
    inactive members is more than the field's value and would be lost in a rebuild from it.
    """
    widget = None
    with_checkboxes: ClassVar[bool] = True
    with_order: ClassVar[bool] = True

    def build(self) -> None:
        enum_type = _enum_type(self.field)
        assert enum_type is not None    # control_class sends any other field to Fallback
        self.members = list(enum_type)
        with ui.column().classes("w-full gap-1"):
            with ui.row().classes("w-full items-center gap-1"):
                self.title(classes="flex-1")
            self.container = ui.column().classes("w-full gap-0 poser-box p-1")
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
            for idx, member in enumerate(self.order):
                is_active = member in self.active
                with ui.row().classes(
                    "w-full items-center gap-2 px-2 py-0.5 rounded"
                    + ("" if self.locked else " cursor-move")
                    + (" poser-active-row" if is_active else " opacity-50")
                ):
                    if self.with_checkboxes and not self.locked:
                        ui.checkbox(
                            value=is_active, on_change=lambda e, m=member: self._check(m, bool(e.value)),
                        ).props("dense").classes("my-0")
                    ui.label(generate_label(member.name)).classes("flex-1")
                    if self.with_order and not self.locked:
                        up = ui.button(
                            icon="arrow_upward", on_click=lambda _, i=idx: self._move(i, -1),
                        ).props("dense flat size=xs").classes("my-0")
                        down = ui.button(
                            icon="arrow_downward", on_click=lambda _, i=idx: self._move(i, 1),
                        ).props("dense flat size=xs").classes("my-0")
                        if idx == 0:
                            up.props("disable")
                        if idx == len(self.order) - 1:
                            down.props("disable")

    def _check(self, member: Enum, active: bool) -> None:
        if active:
            self.active.add(member)
        else:
            self.active.discard(member)
        self._apply()

    def _move(self, idx: int, direction: int) -> None:
        new_idx = idx + direction
        if 0 <= new_idx < len(self.order):
            self.order[idx], self.order[new_idx] = self.order[new_idx], self.order[idx]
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
    """A fixed-length list of numbers as a row of number inputs, each committing on change."""
    widget = Widget.number_list

    def build(self) -> None:
        args = get_args(self.field.type_)
        self.elem_type = args[0] if args else float
        step = self.field.step if self.field.step is not None else (1 if self.elem_type is int else 0.01)
        fmt = "%.0f" if self.elem_type is int else "%.2f"
        self.inputs: list = []
        # poser-number-list: the inputs as low as a list row, so the list stands beside a checklist
        with ui.column().classes("poser-number-list w-full gap-1"):
            self.title()
            with ui.column().classes("w-full gap-0 poser-box p-1"):
                for i, v in enumerate(self.shown):
                    with ui.row().classes("w-full items-center gap-2 px-2 py-0.5 rounded poser-active-row"):
                        num = ui.number(
                            value=v, step=step, format=fmt, min=self.field.min, max=self.field.max,
                        ).props("dense borderless hide-bottom-space" + self.lock()).classes("flex-1")
                        self.inputs.append(num)
                        if not self.locked:
                            _commit_typed(num, lambda val, i=i: self._commit_item(i, val))

    def _commit_item(self, index: int, val) -> None:
        if val is None:
            return
        values = self.value()
        values[index] = self.elem_type(val)
        self.commit(values)

    def show(self, value: Any) -> None:
        for num, v in zip(self.inputs, value):
            num.set_value(v)


class SwitchList(Control):
    """A switch per item of a list of bools, labeled with the item's index, in a row after the title."""
    widget = Widget.switch_list

    def build(self) -> None:
        with ui.row().classes("items-center gap-2"):
            self.title()
            self.container = ui.row().classes("items-center gap-2")
        self._rebuild(self.shown)

    def _rebuild(self, value: list[bool]) -> None:
        self.container.clear()
        with self.container:
            self.switches = [ui.switch(str(index), value=on).props("dense" + self.lock(readonly=False))
                             for index, on in enumerate(value)]
            if not self.locked:
                for index, switch in enumerate(self.switches):
                    switch.on_value_change(lambda e, index=index: self._commit_item(index, bool(e.value)))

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


class Foldable(Protocol):
    """What opens and folds: a layer's card or a group; the expand/collapse-all buttons hold them."""

    @property
    def is_open(self) -> bool: ...

    @property
    def is_deleted(self) -> bool: ...

    def open(self) -> Any: ...

    def close(self) -> Any: ...


def group_classes(depth: int, hue: int | None) -> str:
    """A group box's classes: its fill by its *depth*, the last of `GROUP_DEPTHS` for any deeper, and a top group's
    hue by its position *hue*, the `GROUP_HUES` in turn."""
    classes: str = f"poser-group poser-group--depth-{min(depth, GROUP_DEPTHS - 1)}"
    return classes if hue is None else f"{classes} poser-hue-{hue % GROUP_HUES}"


class GroupBox:
    """A group box, built in the current slot: a thin edge with its title and fold arrow in the top line (HTML's
    `fieldset` and `legend`), its fill a step lighter at each *depth* from its container, up to `GROUP_DEPTHS`; a top
    group's *hue*, its position among its container's, picks one of `GROUP_HUES` in turn, which the boxes inside it
    carry too. Folded, its top line alone. `on_fold` is told each open and fold; `on_all`, when given, gets a button
    beside the title that opens or folds every group inside; `body` is where its content goes."""

    def __init__(self, label: str, *, open: bool = False, description: str = "", depth: int = 0,
                 hue: int | None = None, on_fold: Callable[[bool], None] | None = None,
                 on_all: Callable[[], None] | None = None) -> None:
        self.on_fold: Callable[[bool], None] | None = on_fold
        self.element: ui.element = ui.element("fieldset").classes(group_classes(depth, hue))
        with self.element:
            with ui.element("legend").classes("poser-group-legend") as legend:
                title = ui.label(label)
                if description:
                    title.tooltip(description)
                self.arrow: ui.icon = ui.icon("expand_more").classes("poser-group-arrow")
                if on_all is not None:
                    button = ui.button(icon="unfold_more").props("dense flat round size=xs").classes(
                        "poser-group-all").tooltip("Expand / Collapse All")
                    button.on("click.stop", on_all)     # the click does not fold the group itself
            legend.on("click", self.toggle)
            self.body: ui.column = ui.column().classes("poser-group-body w-full")
        self.is_open: bool = open
        self._show()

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


def card_row(label: str, header: Callable[[], None], *, open: bool = False, description: str = "",
             foldable: bool = True) -> ui.expansion:
    """A card's row, built in the current slot: its label, `description` as the label's tooltip, then what `header`
    builds, and the fold arrow. A row that is not foldable keeps the arrow's place but shows no arrow and does not
    open."""
    exp = ui.expansion(label, value=open).props("duration=0 dense dense-toggle")
    if not foldable:
        exp.props("expand-icon-toggle").classes("poser-no-fold")
    with exp.add_slot("header"):
        with ui.row().classes("w-full items-center gap-1"):
            title = ui.label(label.upper()).classes("flex-1")
            if description:
                title.tooltip(description)
            header()
    return exp


CardBuilder = Callable[[str, BaseSettings | None, Callable[[], None], list[Control]], None]
"""The page's card of a settings instance, built in the current slot: its name, the instance, what builds the rest of
its header, and the list that collects its bound controls. Without an instance it is the header alone
(`card_row`, not foldable)."""


class Layers(NamedTuple):
    """What a layer list shows in its rows: the group of the layers' settings, a child per enum member, named after it
    in lower case, and the page's card builder."""
    settings: BaseSettings
    build_card: CardBuilder


class LayerList(SortableList):
    """A list of an enum's members as layers under its title, in draw order: the bottom first, each row the card of
    the member's settings with arrows that move it and a button that removes it; at the title's right end a "+" button
    whose menu holds the members not in the list, and adds one at the end, on top. A title "<name> · <note>" shows the
    note in grey. A member can be in several lists. A removed member keeps its settings. A member without settings, or every member without
    `layers`, is the card's header alone."""
    widget = Widget.layer_list
    with_checkboxes = False

    def __init__(self, settings: BaseSettings, name: str, field: Field, layers: Layers | None) -> None:
        self.layers: Layers | None = layers
        self.card_controls: list[Control] = []      # the bound controls of the rows' cards
        self.rows: list[Enum] = []                  # the members the rows were built for
        super().__init__(settings, name, field)

    def free(self, value: list[Enum]) -> list[Enum]:
        """The members not in the list *value*, in the enum's order."""
        return [member for member in self.members if member not in value]

    def build(self) -> None:
        enum_type = _enum_type(self.field)
        assert enum_type is not None    # control_class sends any other field to Fallback
        self.members = list(enum_type)
        with ui.column().classes("w-full gap-1 poser-layer-list-body"):
            name, _, note = self.label.partition(" · ")
            with ui.row().classes("w-full items-center no-wrap gap-1 poser-layer-list-title"):
                with ui.row().classes("items-baseline gap-1"):
                    self.tooltip(ui.label(name))
                    if note:
                        ui.label(f"· {note}").classes("poser-muted")
                ui.space()
                with ui.button(icon="add").props("flat dense round size=sm" + self.lock(readonly=False)).classes(
                        "poser-layer-list-add") as self.add:
                    ui.tooltip("Add a monitor")
                    self.menu = ui.menu()
            self.container = ui.column().classes("w-full gap-1 poser-layer-list-rows")
        self._take(self.shown)
        self._rebuild()
        self._show_free(self.shown)

    def _rebuild(self) -> None:
        """A row per member of the list, the card of its settings among the layers; one without settings is the
        card's header alone."""
        unbind_all(self.card_controls)
        self.container.clear()
        self.rows = list(self.order)
        with self.container:
            for index, member in enumerate(self.order):
                buttons: Callable[[], None] = lambda index=index: self._buttons(index)
                if self.layers is None:
                    card_row(member_label(member), buttons, foldable=False).classes("w-full rounded")
                    continue
                key: str = member.name.lower()
                self.layers.build_card(key, self.layers.settings.children.get(key), buttons, self.card_controls)

    def _buttons(self, index: int) -> None:
        """A row's arrows and its remove button; a click on one does not unfold the card."""
        if self.locked:
            return
        for icon, on_click, disabled in (("arrow_upward", lambda: self._move(index, -1), index == 0),
                                         ("arrow_downward", lambda: self._move(index, 1), index == len(self.order) - 1),
                                         ("close", lambda: self._remove(index), False)):
            button = ui.button(icon=icon, on_click=on_click).props("dense flat round size=xs")
            button.on("click.stop", lambda: None)
            if disabled:
                button.props("disable")

    def _remove(self, index: int) -> None:
        del self.order[index]
        self._apply()

    def _add(self, name: str | None) -> None:
        """The member named *name* at the end, on top."""
        member: Enum | None = next((member for member in self.members if member.name == name), None)
        if member is None or member in self.order:
            return
        self.order.append(member)
        self._apply()

    def _pick(self, name: str) -> None:
        """The member named *name* picked in the menu: the menu closes, the member goes at the end, on top."""
        self.menu.close()
        self._add(name)

    def _show_free(self, value: list[Enum]) -> None:
        """The members it can add in the add button's menu; with none the button is off."""
        free: list[Enum] = self.free(value)
        self.menu.clear()
        with self.menu:
            for member in free:
                ui.menu_item(member_label(member), on_click=lambda _, name=member.name: self._pick(name)).props("dense")
        self.add.set_enabled(bool(free) and not self.locked)

    def commit(self, value: Any) -> None:
        self.write(value)
        self._rebuild()
        self._show_free(self.shown)

    def show(self, value: Any) -> None:
        if value != self.rows:
            self._take(value)
            self._rebuild()
        self._show_free(value)

    def unbind(self) -> None:
        super().unbind()
        unbind_all(self.card_controls)


def member_label(member: Enum) -> str:
    """A member's text: its label, else its name."""
    label = getattr(member, "label", None)
    return label if isinstance(label, str) else generate_label(member.name.lower())


def unbind_all(controls: list[Control]) -> None:
    """End the bind of each of *controls*, and empty the list."""
    for control in controls:
        control.unbind()
    controls.clear()


class Point2fControl(Control):
    """Two number inputs, X and Y, behind one value."""
    widget = Widget.point2f

    def build(self) -> None:
        value = self.shown if isinstance(self.shown, Point2f) else Point2f(0.0, 0.0)
        with ui.column().classes("w-full gap-1"):
            self.title()
            with ui.row().classes("w-full items-end gap-2 no-wrap"):
                self.x = self._input("X", value.x)
                self.y = self._input("Y", value.y)
        if not self.locked:
            _commit_typed(self.x, lambda v: self.commit(Point2f(float(v), self.value().y)) if v is not None else None)
            _commit_typed(self.y, lambda v: self.commit(Point2f(self.value().x, float(v))) if v is not None else None)

    def _input(self, label: str, value: float):
        return ui.number(label=label, value=value, step=0.01, format="%.3f").props(
            "dense outlined" + self.lock()
        ).classes("flex-1")

    def show(self, value: Any) -> None:
        if isinstance(value, Point2f):
            self.x.set_value(value.x)
            self.y.set_value(value.y)


class RectControl(Control):
    """Four number inputs, X, Y, W and H, behind one value."""
    widget = Widget.rect

    def build(self) -> None:
        value = self.shown if isinstance(self.shown, Rect) else Rect(0.0, 0.0, 0.0, 0.0)
        with ui.column().classes("w-full gap-1"):
            self.title()
            with ui.row().classes("w-full items-end gap-2 no-wrap"):
                self.x = self._input("X", value.x)
                self.y = self._input("Y", value.y)
                self.w = self._input("W", value.width)
                self.h = self._input("H", value.height)
        if self.locked:
            return

        def commit_part(part: str, v) -> None:
            if v is None:
                return
            cur = self.value()
            parts = {"x": cur.x, "y": cur.y, "w": cur.width, "h": cur.height}
            parts[part] = float(v)
            self.commit(Rect(parts["x"], parts["y"], parts["w"], parts["h"]))
        for part, element in (("x", self.x), ("y", self.y), ("w", self.w), ("h", self.h)):
            _commit_typed(element, lambda v, p=part: commit_part(p, v))

    def _input(self, label: str, value: float):
        return ui.number(label=label, value=value, step=0.01, format="%.3f").props(
            "dense outlined" + self.lock()
        ).classes("flex-1")

    def show(self, value: Any) -> None:
        if isinstance(value, Rect):
            self.x.set_value(value.x)
            self.y.set_value(value.y)
            self.w.set_value(value.width)
            self.h.set_value(value.height)


# -- the controls no Widget names ----------------------------------------------

class Fallback(Control):
    """A read-only label for a type without a control of its own."""
    widget = Widget.default
    natural = True

    def build(self) -> None:
        with ui.row().classes("items-center gap-2"):
            self.title()
            self.text = ui.label(str(self.shown)).classes("poser-value")

    def show(self, value: Any) -> None:
        self.text.set_text(str(value))


class InitField(Control):
    """An init-only field as its title and value; it cannot change, so it binds nothing."""
    natural = True

    def build(self) -> None:
        with ui.row().classes("items-center gap-2 no-wrap"):
            self.title(classes="truncate")
            ui.label(str(self.shown)).classes("poser-value italic")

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


def build_control(settings: BaseSettings, name: str, field: Field, layers: Layers | None = None) -> Control:
    """Build the control of one field in the current slot; `layers` are what a layer list shows in its rows."""
    cls = control_class(field)
    if issubclass(cls, LayerList):
        return cls(settings, name, field, layers)
    return cls(settings, name, field)


def column_span(field: Field) -> int:
    """The columns of the grid a field spans at least: the columns its `width` names, else its widget's (`SPANS`)."""
    if field.width is not None:
        return max(1, min(field.width, COLUMNS))
    return SPANS.get(Widget.resolve(field), 4)


def build_entry(settings: BaseSettings, name: str, field: Field, layers: Layers | None = None) -> Control:
    """Build one visible field of a group: the control in a div carrying the field marker (`poser-field`), the classes
    the toggles hide it by, its wiring classes, its span in the grid (`column_span`), the mark of a control that grows
    to its natural width (`Control.natural`) and its description, which a tap on its name shows on a phone
    (`panel.showDescriptions` in static/panel.js)."""
    css = " ".join(c for c in ("poser-field", hide_css_class(field), _wiring_css_class(settings, name)) if c)
    widget: Widget = Widget.resolve(field)
    with ui.element("div").classes(css).style(f"--span: {column_span(field)}") as entry:
        if field.widget == Widget.button:
            control: Control = ActionButton(settings, name, field)
        elif field.access is Access.INIT:
            control = InitField(settings, name, field)
        else:
            if widget is Widget.layer_list:
                entry.classes("poser-layer-list")
            control = build_control(settings, name, field, layers)
    if control.natural:
        entry.props["data-fit"] = "natural"
    elif control.fits:
        entry.props["data-fit"] = "texts"
    if control.description:
        entry.props["data-description"] = control.description
    return control
