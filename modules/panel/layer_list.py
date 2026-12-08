"""LayerList — a group list's children as layers in draw order, and LayerLists, the lists of one settings instance with
their chip row (PANEL.md, The layer lists)."""

from __future__ import annotations

from enum import Enum
from typing import Callable

from nicegui import ui

from modules.settings import BaseSettings, Field, ListChange, SettingsList

from .chip_row import ChipRow
from .controls import Bound, ListBox, ListFold, TitleSwitch, grip, member_label, sortable, unbind_all

LayerCard = Callable[[str, str, BaseSettings, Callable[[], None], list[Bound]], None]
"""The page's row of a group list's child, built in the current slot: its id, its text, its settings, what builds the
rest of its row (its remove and its drag handle), and the list that collects its bound controls."""


class LayerLists:
    """The layer lists of one settings instance and their chip row (`ChipRow`): a chip per kind of the lists, in the
    order of the kinds' enum. A chip dragged into a list, or a kind picked in a list's add menu, adds a new child of
    the kind, so a list may hold two of a kind. The first list always shows, then each list that holds a child, then
    the first empty list as one row that takes a new layer (`LayerList.show_use`); the other empty lists are hidden.
    The chips are off while the lists are inactive."""

    def __init__(self, first: SettingsList) -> None:
        self.kinds: list[Enum] = list(first.kinds)
        self.inactive: bool = first.inactive
        self.group: str = f"poser-layers-{id(self)}"    # the SortableJS group of the chip row and the lists
        self.lists: list[LayerList] = []
        self.chips: dict[str, ui.element] = {}

    def label(self, kind: Enum) -> str:
        return member_label(kind)

    def build_chips(self) -> None:
        """The chip row, in the current slot."""
        with ChipRow(self.group).classes("poser-layer-chips").on_drop(self._dropped):
            for kind in self.kinds:
                with ui.element("div").classes("poser-layer-chip").props(f'data-kind="{kind.name}"') as chip:
                    ui.label(self.label(kind))
                    ui.icon("drag_handle").classes("poser-icon")
                if self.inactive:
                    chip.classes("poser-off")
                self.chips[kind.name] = chip
        self.changed()

    def changed(self) -> None:
        """A list changed: the lists in use show, with the first empty one as the new list."""
        new_shown: bool = False
        for index, layer_list in enumerate(self.lists):
            used: bool = index == 0 or bool(layer_list.settings_list.ids())
            layer_list.show_use(new=not used and not new_shown, hidden=not used and new_shown)
            new_shown = new_shown or not used

    def find(self, list_id: int) -> LayerList | None:
        """The list whose rows' container has id *list_id*."""
        return next((layer_list for layer_list in self.lists if layer_list.container.id == list_id), None)

    def _dropped(self, kind: str, list_id: int, index: int) -> None:
        target: LayerList | None = self.find(list_id)
        if target is not None and not target.locked:
            target.insert(kind, index)


class LayerList:
    """A group list's children as layers under its title, in draw order: the bottom first, each row the page's row of
    the child (`LayerCard`) with its remove and its drag handle. At the title row's right the switch *switch* names on
    *owner*, when it is given, and an add icon whose menu holds every kind and adds a new child at the end, on top.
    A drag moves a child within the list or into another of *lists*, with its id and its settings. It follows the list's
    changes (`SettingsList.on_change`), its own and the app's, and builds its rows again at each; `unbind` ends that."""

    def __init__(self, settings_list: SettingsList, label: str, build_card: LayerCard, lists: LayerLists, *,
                 owner: BaseSettings | None = None, switch: str | None = None, description: str = "",
                 fold: ListFold | None = None) -> None:
        self.settings_list: SettingsList = settings_list
        self.label: str = label
        self.description: str = description
        self.build_card: LayerCard = build_card
        self.lists: LayerLists = lists
        self.owner: BaseSettings | None = owner
        self.switch_name: str | None = switch
        self.fold: ListFold | None = fold
        self.locked: bool = settings_list.inactive
        self.switch: TitleSwitch | None = None      # the switch at the title's right
        self.title_label: ui.label | None = None
        self.card_controls: list[Bound] = []      # the bound controls of the rows' layers
        self.rows: list[str] = []                   # the ids the rows were built for
        lists.lists.append(self)
        self.build()
        settings_list.on_change.add_callback(self._changed)

    def build(self) -> None:
        self.list = ListBox(None, self.fold, title=self._title)
        self.container = self.list.rows
        if not self.locked:
            sortable(self.container, self._moved, group=self.lists.group, on_carry=self._carried)
        self._rebuild()
        self.lists.changed()

    def _title(self) -> None:
        """The title row's name, a line to the right end, there the add icon with its menu and the switch *switch*
        names as an eye (`TitleSwitch`); a click on an icon does not fold the list. As the new list it reads
        "New <name>" with a hint, its number and its line left out."""
        with ui.row().classes("items-baseline gap-1 no-wrap"):
            self.title_label = ui.label(self.label).classes("poser-list-name")
            if self.description:
                with self.title_label:
                    ui.tooltip(self.description).props('delay=500')
            ui.label(f"New {self.label.rstrip('0123456789 ').lower()}").classes("poser-list-new-name")
            ui.label("· drag new layer here").classes("poser-field-name poser-list-new-hint")
        ui.element("div").classes("poser-list-line")
        with ui.icon("o_add").classes("poser-icon poser-list-add") as self.add:
            ui.tooltip("Add a layer")
            with ui.menu() as self.menu:
                for kind in self.lists.kinds:
                    ui.menu_item(self.lists.label(kind), on_click=lambda _, kind=kind: self._pick(kind.name)).props("dense")
        if self.locked:
            self.add.classes(add="poser-off")
            self.menu.props("no-parent-event")
        self.add.on("click.stop", lambda: None)
        if self.owner is not None and self.switch_name is not None:
            field: Field = self.owner.fields[self.switch_name]
            self.switch = TitleSwitch(self.owner, self.switch_name, field)

    def _rebuild(self) -> None:
        """A row per child, in order, the page's row of its settings."""
        unbind_all(self.card_controls)
        self.container.clear()
        items = self.settings_list.items()
        self.rows = [child_id for child_id, _, _ in items]
        with self.container:
            for child_id, kind, child in items:
                self.build_card(child_id, member_label(kind), child, lambda child_id=child_id: self._buttons(child_id),
                                self.card_controls)
        self.list.pad(len(items))

    def _buttons(self, child_id: str) -> None:
        """A row's remove and its drag handle; a click on one does not unfold the row."""
        if self.locked:
            return
        remove = ui.icon("close").classes("poser-icon").tooltip("Remove")
        remove.on("click.stop", lambda: self._remove(child_id))
        grip()

    def _changed(self, _change: ListChange) -> None:
        self._rebuild()
        self.lists.changed()

    # -- what the user does ----------------------------------------------------------

    def _remove(self, child_id: str) -> None:
        if child_id in self.settings_list.ids():
            self.settings_list.remove(child_id)

    def _moved(self, old: int, new: int) -> None:
        """A row dragged from *old* to *new*."""
        ids: list[str] = self.settings_list.ids()
        if old == new or not (0 <= old < len(ids) and 0 <= new < len(ids)):
            return
        self.settings_list.move(ids[old], new)

    def _carried(self, index: int, list_id: int, new: int) -> None:
        """Its row at *index* dragged into the list with container *list_id*, at *new*: the child moves there with its
        id and its settings; a locked or unknown list takes nothing and both rebuild."""
        target: LayerList | None = self.lists.find(list_id)
        ids: list[str] = self.settings_list.ids()
        if target is None or target.locked or not 0 <= index < len(ids):
            self._rebuild()
            if target is not None:
                target._rebuild()
            return
        child_id: str = ids[index]
        kind: Enum = self.settings_list.kind_of(child_id)
        child: BaseSettings = self.settings_list.remove(child_id)
        target.settings_list.insert(child_id, kind, child, new)

    def insert(self, kind: str, index: int) -> None:
        """A new child of *kind* at *index*, the end when *index* is past it."""
        self.settings_list.add(kind, index)

    def _pick(self, kind: str) -> None:
        """The kind picked in the menu: the menu closes, a new child goes at the end, on top."""
        self.menu.close()
        self.insert(kind, len(self.settings_list.ids()))

    def show_use(self, *, new: bool, hidden: bool) -> None:
        """Shown as the new list, one row that takes a dropped chip or an added kind, or hidden, or as itself."""
        self.list.element.classes(add="poser-list--new") if new else self.list.element.classes(remove="poser-list--new")
        self.list.element.classes(add="poser-list--hidden") if hidden else self.list.element.classes(
            remove="poser-list--hidden")

    def unbind(self) -> None:
        """End the bind: the client is gone."""
        self.settings_list.on_change.remove_callback(self._changed)
        unbind_all(self.card_controls)
        if self.switch is not None:
            self.switch.unbind()
        if self in self.lists.lists:
            self.lists.lists.remove(self)
