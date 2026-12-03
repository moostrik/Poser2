"""The page's layout from the settings: a group with advanced fields of its own has its advanced line and one without
has none, and a field's width in its block follows its widget and its `width` hint."""

import unittest
from enum import Enum

from modules.settings import BaseSettings, Field, Group, Widget, mirror

from ..controls import MAX_SPAN, column_span
from ..page import advanced_count


class Mode(Enum):
    A = 0
    B = 1


class Orbit(BaseSettings):
    yaw: Field[float] = Field(0.0, min=-180.0, max=180.0)


class Monitor(BaseSettings):
    texture: Field[Mode] = Field(Mode.A)
    scale: Field[float] = Field(1.0, min=0.0, max=10.0, advanced=True)
    legend: Field[bool] = Field(True, advanced=True)
    port: Field[int] = Field(666, advanced=True, visible=False)
    orbit: Group[Orbit] = Group(Orbit)


class Widths(BaseSettings):
    gain: Field[float] = Field(1.0, min=0.0, max=2.0)
    wide: Field[float] = Field(1.0, min=0.0, max=2.0, width=2)
    widest: Field[float] = Field(1.0, min=0.0, max=2.0, width=9)
    order: Field[list[Mode]] = Field([Mode.A], widget=Widget.order)
    layers: Field[list[Mode]] = Field([Mode.A], widget=Widget.layer_list)


class TestAdvancedLine(unittest.TestCase):

    def test_a_group_with_advanced_fields_counts_its_visible_own(self) -> None:
        self.assertEqual(advanced_count(Monitor()), 2)

    def test_a_group_without_advanced_fields_has_no_line(self) -> None:
        self.assertEqual(advanced_count(Monitor().orbit), 0)

    def test_the_mirror_keeps_the_count(self) -> None:
        copy = mirror.build_mirror(mirror.describe(Monitor()))
        self.assertEqual(advanced_count(copy), 2)
        self.assertEqual(advanced_count(copy.children["orbit"]), 0)


class TestColumnSpan(unittest.TestCase):

    def setUp(self) -> None:
        self.fields = Widths().fields

    def test_a_field_is_one_column(self) -> None:
        self.assertEqual(column_span(self.fields["gain"]), "")

    def test_a_width_hint_spans_columns_up_to_the_widest(self) -> None:
        self.assertEqual(column_span(self.fields["wide"]), "poser-span-2")
        self.assertEqual(column_span(self.fields["widest"]), f"poser-span-{MAX_SPAN}")

    def test_a_list_fills_the_row_and_a_layer_list_has_its_own(self) -> None:
        self.assertEqual(column_span(self.fields["order"]), "poser-full")
        self.assertEqual(column_span(self.fields["layers"]), "")


if __name__ == "__main__":
    unittest.main()
