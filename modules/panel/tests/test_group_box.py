"""A group box opens and folds, tells each change once, and keeps its open state under its card's key in the panel
state; the box's elements are left out (no test builds a page)."""

import tempfile
import unittest
from pathlib import Path

from modules.panel.controls import GROUP_DEPTHS, GROUP_HUES, GroupBox, group_classes
from modules.panel.state import STATE_FILE, PanelState


class _Element:
    """The box's element as far as its fold goes: its classes."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def classes(self, add: str | None = None, remove: str | None = None) -> "_Element":
        self.names |= set((add or "").split())
        self.names -= set((remove or "").split())
        return self


def box(open: bool, state: PanelState, key: str) -> GroupBox:
    """A group box without its page: its fold wired to the state as `page.group_box` wires it."""
    made: GroupBox = GroupBox.__new__(GroupBox)
    made.element = _Element()
    made.on_fold = lambda is_open: state.set_card_open(key, is_open)
    made.is_open = open
    made._show()
    return made


class TestGroupBox(unittest.TestCase):

    def setUp(self) -> None:
        self.state = PanelState(Path(tempfile.mkdtemp()) / STATE_FILE)
        self.state.load()
        self.key = PanelState.card_key("setup.flow", "fluid")

    def test_folded_is_a_class_on_the_box(self) -> None:
        group = box(False, self.state, self.key)
        self.assertIn("poser-group--folded", group.element.classes().names)
        group.open()
        self.assertNotIn("poser-group--folded", group.element.classes().names)

    def test_the_open_state_is_kept_under_the_card_s_key(self) -> None:
        group = box(self.state.card_open(self.key), self.state, self.key)
        group.toggle()
        self.assertTrue(self.state.card_open(self.key))
        group.close()
        self.assertFalse(self.state.card_open(self.key))

    def test_a_box_is_a_step_lighter_per_depth_up_to_the_last(self) -> None:
        self.assertEqual(group_classes(0, None), "poser-group poser-group--depth-0")
        self.assertEqual(group_classes(5, None), f"poser-group poser-group--depth-{GROUP_DEPTHS - 1}")

    def test_top_groups_take_the_hues_in_turn(self) -> None:
        self.assertTrue(group_classes(0, 1).endswith(" poser-hue-1"))
        self.assertTrue(group_classes(0, GROUP_HUES).endswith(" poser-hue-0"))

    def test_no_change_tells_nothing(self) -> None:
        told: list[bool] = []
        group = box(True, self.state, self.key)
        group.on_fold = told.append
        group.open()
        group.close()
        group.close()
        self.assertEqual(told, [False])


if __name__ == "__main__":
    unittest.main()
