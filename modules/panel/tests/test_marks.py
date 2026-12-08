"""The unsaved marks: an element is marked while a changed path is its own or lies under it; a tab also while its
part has no file loaded; a gone element leaves them."""

import unittest
from types import SimpleNamespace
from typing import Any

from modules.settings import BaseSettings, Field, Group
from modules.utils import Broadcast

from ..marks import UNSAVED, Marks


class Inner(BaseSettings):
    gain: Field[float] = Field(1.0)


class Outer(BaseSettings):
    rate: Field[float] = Field(30.0)
    inner: Group[Inner] = Group(Inner)


class Root(BaseSettings):
    outer: Group[Outer] = Group(Outer)
    other: Group[Inner] = Group(Inner)


class Element:
    """A page element as the marks use it: its classes and whether it is gone."""

    def __init__(self) -> None:
        self.names: set[str] = set()
        self.is_deleted: bool = False

    def classes(self, add: str | None = None, remove: str | None = None) -> "Element":
        if add:
            self.names.add(add)
        if remove:
            self.names.discard(remove)
        return self


def file(name: str | None = "studio") -> Any:
    return SimpleNamespace(name=name, paths=frozenset(), on_change=Broadcast(name="file"))


class TestMarks(unittest.TestCase):

    def setUp(self) -> None:
        self.root = Root()
        self.file = file()
        self.marks = Marks(self.root, {"setup": self.file})

    def change(self, *paths: str) -> None:
        self.file.paths = frozenset(paths)
        self.file.on_change()

    def marked(self, element: Element) -> bool:
        return UNSAVED in element.names

    def test_a_field_a_group_above_it_and_nothing_beside_it(self) -> None:
        field, inner, outer, other = Element(), Element(), Element(), Element()
        self.marks.add(field, self.root.outer.inner, "gain")
        self.marks.add(inner, self.root.outer.inner)
        self.marks.add(outer, self.root.outer)
        self.marks.add(other, self.root.other)
        self.change("outer.inner.gain")
        self.assertEqual([self.marked(e) for e in (field, inner, outer, other)], [True, True, True, False])
        self.change()
        self.assertEqual([self.marked(e) for e in (field, inner, outer, other)], [False, False, False, False])

    def test_a_field_is_not_marked_by_one_whose_name_it_starts(self) -> None:
        rate = Element()
        self.marks.add(rate, self.root.outer, "rate")
        self.change("outer.rates")
        self.assertFalse(self.marked(rate))

    def test_a_tab_without_a_loaded_file(self) -> None:
        tab, part = Element(), file(None)
        marks = Marks(self.root, {"setup": self.file, "outer": part})
        marks.add_tab(tab, "outer", part)
        self.assertTrue(self.marked(tab))
        part.name = "studio"
        part.on_change()
        self.assertFalse(self.marked(tab))

    def test_a_gone_element_leaves_the_marks(self) -> None:
        gone = Element()
        self.marks.add(gone, self.root.outer)
        gone.is_deleted = True
        self.change("outer.rate")
        self.assertFalse(self.marked(gone))
        self.assertEqual(self.marks._marks, [])

    def test_unbind_stops_following(self) -> None:
        field = Element()
        self.marks.add(field, self.root.outer, "rate")
        self.marks.unbind()
        self.change("outer.rate")
        self.assertFalse(self.marked(field))


if __name__ == "__main__":
    unittest.main()
