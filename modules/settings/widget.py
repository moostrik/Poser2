"""Widget — the panel hint of a Field: which control shows it.

The hint is pure data; the panel (``modules/panel/controls.py``) holds one builder per member.
``Widget.resolve()`` maps ``Widget.default`` to the member a field's type and parameters call for.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING, get_origin, get_args

from modules.utils import Color, Point2f, Rect

if TYPE_CHECKING:
    from .field import Field


class Widget(Enum):
    """The control a field is shown with; ``default`` lets ``resolve()`` pick one.

    List widgets:
        - ``checklist`` — checkboxes only (pick items, no reorder)
        - ``playlist``  — checkboxes + reorder arrows (pick and arrange)
        - ``order``     — reorder arrows only (arrange, no selection)
    """

    default = auto()
    # bool widgets
    switch = auto()
    toggle = auto()
    button = auto()
    status = auto()         # read-only badge: "<label> OK" in green when True, "<label> WARNING" in red when False;
                            # with ``options`` naming the field of its value, "<label> <value>" in the same colors
    # numeric widgets
    slider = auto()
    log_slider = auto()     # logarithmic slider for values spanning decades; needs min > 0
    number = auto()
    knob = auto()
    number_field = auto()
    timeline = auto()       # in and out handles on a bar: a two-item list, with ``options`` naming the [position, length] field
    # enum widgets
    select = auto()
    radio = auto()
    # string widgets
    input = auto()
    ip_field = auto()
    textarea = auto()
    text_select = auto()
    path_select = auto()    # a dotted path from another field's list, picked a level at a time
    # value-object widgets
    color = auto()
    color_alpha = auto()
    point2f = auto()
    rect = auto()
    # list widgets
    checklist = auto()
    playlist = auto()
    order = auto()
    number_list = auto()
    switch_list = auto()    # a switch per item of a list[bool], labeled with the item's index
    viewer_stacks = auto()  # a switch per viewer of a list[bool] and under it its monitors, from top to bottom, with
                            # ``options`` naming the field of their paths and ``count`` the one of how many viewers

    @property
    def types(self) -> tuple[type, ...] | None:
        """Compatible field types, or ``None`` for *any type*."""
        return _TYPES[self]

    def accepts(self, field_type: type) -> bool:
        """Return True if this widget is compatible with *field_type*."""
        if self is Widget.default:
            return True
        exact = _EXACT_TYPES.get(self)
        if exact is not None:
            return field_type is exact
        types = _TYPES[self]
        assert types is not None    # None only for default and the exact types, both handled above
        origin = get_origin(field_type)
        if origin is not None:
            field_type = origin  # list[Enum] → list
        # bool is a subclass of int — reject it for numeric widgets
        if field_type is bool and bool not in types:
            return False
        for t in types:
            if t is Enum:
                # Accept any Enum subclass
                if isinstance(field_type, type) and issubclass(field_type, Enum):
                    return True
            elif field_type is t:
                return True
            elif isinstance(field_type, type) and issubclass(field_type, t):
                return True
        return False

    @classmethod
    def resolve(cls, field: Field) -> Widget:
        """Map ``Widget.default`` to a concrete widget based on field metadata.

        If the field already has a non-default widget, return it unchanged.
        """
        if field.widget is not cls.default:
            return field.widget

        ft = field.type_

        # Generic list → checklist (enum elements), number_list (numeric elements) or switch_list (bool elements)
        if get_origin(ft) is list:
            args = get_args(ft)
            if args and args[0] in (int, float):
                return cls.number_list
            if args and args[0] is bool:
                return cls.switch_list
            return cls.checklist

        # bool → toggle
        if ft is bool:
            return cls.toggle

        # int / float with min+max → slider, otherwise → number
        if ft in (int, float):
            if field.min is not None and field.max is not None:
                return cls.slider
            return cls.number

        # Enum subclass → select
        if isinstance(ft, type) and issubclass(ft, Enum):
            return cls.select

        # str → input
        if ft is str:
            return cls.input

        # Color → color (no alpha)
        if ft is Color:
            return cls.color

        if ft is Point2f:
            return cls.point2f

        if ft is Rect:
            return cls.rect

        # Fallback — return default (panel renders a read-only label)
        return cls.default

    # -- Dunder --------------------------------------------------------------

    def __repr__(self) -> str:
        return f"Widget.{self.name}"


# The field types each widget shows; None for the ones that take any type or one exact type.
_TYPES: dict[Widget, tuple[type, ...] | None] = {
    Widget.default: None,
    Widget.switch: (bool,),
    Widget.toggle: (bool,),
    Widget.button: (bool,),
    Widget.status: (Enum,),
    Widget.slider: (int, float),
    Widget.log_slider: (int, float),
    Widget.number: (int, float),
    Widget.knob: (int, float),
    Widget.number_field: (int, float),
    Widget.timeline: (list,),
    Widget.select: (Enum,),
    Widget.radio: (Enum,),
    Widget.input: (str,),
    Widget.ip_field: (str,),
    Widget.textarea: (str,),
    Widget.text_select: (str,),
    Widget.path_select: (str,),
    Widget.color: None,
    Widget.color_alpha: None,
    Widget.point2f: None,
    Widget.rect: None,
    Widget.checklist: (list,),
    Widget.playlist: (list,),
    Widget.order: (list,),
    Widget.number_list: (list,),
    Widget.switch_list: (list,),
    Widget.viewer_stacks: (list,),
}

# The widgets that take exactly one value-object type.
_EXACT_TYPES: dict[Widget, type] = {
    Widget.color: Color,
    Widget.color_alpha: Color,
    Widget.point2f: Point2f,
    Widget.rect: Rect,
}
