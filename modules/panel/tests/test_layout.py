"""The page's layout from the settings: a field's span in the grid follows its widget and its `width` hint."""

import unittest
from enum import Enum

from modules.settings import BaseSettings, Field, Widget
from modules.utils import Color, Rect

from ..controls import COLUMNS, CONTROLS, SPANS, InitField, column_span


class Mode(Enum):
    A = 0
    B = 1


class Widths(BaseSettings):
    gain: Field[float] = Field(1.0, min=0.0, max=2.0)
    mode: Field[Mode] = Field(Mode.A)
    tint: Field[Color] = Field(Color(1.0, 1.0, 1.0, 1.0))
    switch: Field[bool] = Field(True)
    count: Field[int] = Field(1, widget=Widget.number)
    go: Field[bool] = Field(False, widget=Widget.button)
    order: Field[list[Mode]] = Field([Mode.A], widget=Widget.order)
    layers: Field[list[Mode]] = Field([Mode.A], widget=Widget.layer_list)
    area: Field[Rect] = Field(Rect(0.0, 0.0, 1.0, 1.0))
    wide: Field[float] = Field(1.0, min=0.0, max=2.0, width=6)
    widest: Field[float] = Field(1.0, min=0.0, max=2.0, width=20)


class TestColumnSpan(unittest.TestCase):

    def setUp(self) -> None:
        self.fields = Widths().fields

    def span(self, name: str) -> int:
        return column_span(self.fields[name])

    def test_a_slider_and_a_select_are_three_a_row(self) -> None:
        self.assertEqual(self.span("gain"), 4)
        self.assertEqual(self.span("mode"), 4)

    def test_a_color_spans_three(self) -> None:
        self.assertEqual(self.span("tint"), 3)

    def test_a_switch_and_a_number_span_two(self) -> None:
        for name in ("switch", "count"):
            self.assertEqual(self.span(name), 2, name)

    def test_a_button_spans_one(self) -> None:
        self.assertEqual(self.span("go"), 1)

    def test_a_list_a_rect_and_a_layer_list_span_four_five_and_six(self) -> None:
        self.assertEqual(self.span("order"), 4)
        self.assertEqual(self.span("area"), 5)
        self.assertEqual(self.span("layers"), COLUMNS // 2)

    def test_a_width_hint_gives_the_span_up_to_the_row(self) -> None:
        self.assertEqual(self.span("wide"), 6)
        self.assertEqual(self.span("widest"), COLUMNS)

    def test_every_widget_has_a_span(self) -> None:
        self.assertEqual(set(Widget) - set(SPANS), {Widget.default})

    def test_a_control_of_fixed_parts_fits_its_natural_width(self) -> None:
        natural = {widget for widget, cls in CONTROLS.items() if cls.natural}
        self.assertEqual(natural, {Widget.button, Widget.switch, Widget.radio, Widget.status, Widget.number,
                                   Widget.color_alpha, Widget.point2f, Widget.rect, Widget.default})
        self.assertTrue(InitField.natural)


if __name__ == "__main__":
    unittest.main()
