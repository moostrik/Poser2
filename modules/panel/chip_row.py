"""ChipRow — a row of chips, each dragged into a list of its group as a copy (see ``chip_row.js``).

NiceGUI's `make_sortable` moves the dragged element itself into the target list, on the page and on the server; a
chip stays in its row, so the row drags with SortableJS's own copy and tells the server where it was dropped.
"""

from __future__ import annotations

from typing import Callable

from nicegui.element import Element
from nicegui.elements.sortable.sortable import Sortable     # registers the SortableJS module the row imports


class ChipRow(Element, component="chip_row.js"):
    """A row of chips, built as its children: one with `data-kind` dragged into a list of SortableJS group *group*
    tells ``on_drop`` its kind, the list's element id and the index it was dropped at; a chip with `poser-off` does
    not drag."""

    def __init__(self, group: str) -> None:
        super().__init__()
        self._props["group"] = group

    def on_drop(self, callback: Callable[[str, int, int], None]) -> ChipRow:
        """Call *callback* with the kind, the target list's element id and the index of each drop."""
        self.on("drop", lambda e: callback(str(e.args["kind"]), int(e.args["list_id"]), int(e.args["index"])))
        return self
