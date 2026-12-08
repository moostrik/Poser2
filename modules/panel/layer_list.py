"""LayerList — a group list's children as layers in draw order, and LayerLists, the lists of one settings instance with
their chip row (PANEL.md, The layer lists)."""

from __future__ import annotations

from enum import Enum
from typing import Callable

from nicegui import ui

from modules.settings import BaseSettings, Field, ListChange, SettingsList

from .chip_row import ChipRow
from .controls import Bound, GroupBox, LayerRow, ListFold, TitleSwitch, eye, member_label, sortable, unbind_all

CHIP_SPAN = 2       # the columns of the grid a chip spans

LayerCard = Callable[[str, str, BaseSettings, Callable[[], None], list[Bound]], None]
"""The page's row of a group list's child, built in the current slot: its id, its text, its settings, what builds the
rest of its row after its settings icon (its eye and its remove), and the list that collects its bound controls."""


class LayerLists:
    """The layer lists of one settings instance and their chip row (`ChipRow`): a chip per kind of the lists, in the
    order of the kinds' enum, each a `LayerRow` without icons on the grid. A chip dragged into a list adds a new child of the kind where it is dropped, so a list
    may hold two of a kind. Each list that holds a child shows, then the first empty list as one row that takes a new
    layer (`LayerList.show_use`); the other empty lists are hidden. A list removed takes the place of none: the later
    lists move one down (`remove`). The chips are off while the lists are inactive."""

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
        with ChipRow(self.group).classes("poser-layer-chips poser-block").on_drop(self._dropped):
            for kind in self.kinds:
                chip: ui.element = LayerRow(self.label(kind)).element
                chip.classes("poser-field poser-layer-chip").props(f'data-kind="{kind.name}"').style(
                    f"--span: {CHIP_SPAN}")
                if self.inactive:
                    chip.classes("poser-off")
                self.chips[kind.name] = chip
        self.changed()

    def changed(self) -> None:
        """A list changed: the lists in use show, with the first empty one as the new list."""
        new_shown: bool = False
        for index, layer_list in enumerate(self.lists):
            used: bool = bool(layer_list.settings_list.ids())
            layer_list.show_use(new=not used and not new_shown, hidden=not used and new_shown)
            new_shown = new_shown or not used

    def remove(self, removed: LayerList) -> None:
        """*removed*'s children out, then each later list's children, with their ids, settings and whether each is on,
        and its switch one list down; the last list ends empty, its switch at its default. Each child goes as a
        remove and an add, as a drag moves it."""
        at: int = self.lists.index(removed)
        for child_id in removed.settings_list.ids():
            removed.settings_list.remove(child_id)
        for target, source in zip(self.lists[at:], self.lists[at + 1:]):
            for child_id, kind, _ in source.settings_list.items():
                enabled: bool = source.settings_list.is_enabled(child_id)
                target.settings_list.insert(child_id, kind, source.settings_list.remove(child_id), None, enabled)
            if target.owner is not None and target.switch_name is not None and source.owner is not None \
                    and source.switch_name is not None:
                setattr(target.owner, target.switch_name, getattr(source.owner, source.switch_name))
        last: LayerList = self.lists[-1]
        if last.owner is not None and last.switch_name is not None:
            setattr(last.owner, last.switch_name, last.owner.fields[last.switch_name].default)

    def find(self, list_id: int) -> LayerList | None:
        """The list whose rows' container has id *list_id*."""
        return next((layer_list for layer_list in self.lists if layer_list.container.id == list_id), None)

    def _dropped(self, kind: str, list_id: int, index: int) -> None:
        target: LayerList | None = self.find(list_id)
        if target is not None and not target.locked:
            target.insert(kind, index)


class LayerList:
    """A group list's children as layers in a group box (`GroupBox`) at *depth*, in draw order: the bottom first, each row the page's row of
    the child (`LayerCard`) with its eye, which turns it on and off, and its remove; the whole row drags. At the title
    row's right the switch *switch* names on *owner*, when it is given, and a remove that takes the list out
    (`LayerLists.remove`).
    A drag moves a child within the list or into another of *lists*, with its id and its settings. It follows the list's
    changes (`SettingsList.on_change`), its own and the app's, and builds its rows again at each; `unbind` ends that."""

    def __init__(self, settings_list: SettingsList, label: str, build_card: LayerCard, lists: LayerLists, *,
                 owner: BaseSettings | None = None, switch: str | None = None, description: str = "",
                 fold: ListFold | None = None, depth: int = 0) -> None:
        self.settings_list: SettingsList = settings_list
        self.label: str = label
        self.description: str = description
        self.build_card: LayerCard = build_card
        self.lists: LayerLists = lists
        self.owner: BaseSettings | None = owner
        self.switch_name: str | None = switch
        self.fold: ListFold | None = fold
        self.depth: int = depth
        self.locked: bool = settings_list.inactive
        self.switch: TitleSwitch | None = None      # the switch at the title's right
        self.title_label: ui.label | None = None
        self.card_controls: list[Bound] = []      # the bound controls of the rows' layers
        self.rows: list[str] = []                   # the ids the rows were built for
        lists.lists.append(self)
        self.build()
        settings_list.on_change.add_callback(self._changed)

    def build(self) -> None:
        self.box = GroupBox(self.label, open=self.fold.open if self.fold is not None else True,
                            description=self.description, depth=self.depth,
                            on_fold=self.fold.on_fold if self.fold is not None else None, title_end=self._title)
        self.box.element.classes("poser-layer-group")
        self.title_label = self.box.title
        with self.box.body:
            self.container = ui.column().classes("poser-layer-rows")
        if not self.locked:
            sortable(self.container, self._moved, group=self.lists.group, on_carry=self._carried, whole=True)
        self._rebuild()
        self.lists.changed()

    def _title(self) -> None:
        """The title row's right end, after the group's line: the switch *switch* names as an eye (`TitleSwitch`) and a
        remove that takes the list out (`LayerLists.remove`); a click on an icon does not fold the list. As the new list
        the title reads "New <name>" with a hint, its name, line, eye and remove left out."""
        ui.label(f"New {self.label.rstrip('0123456789 ').lower()}").classes("poser-list-new-name")
        ui.label("· drag a layer here").classes("poser-field-name poser-list-new-hint")
        if self.owner is not None and self.switch_name is not None:
            field: Field = self.owner.fields[self.switch_name]
            self.switch = TitleSwitch(self.owner, self.switch_name, field)
        if not self.locked:
            remove = ui.icon("close").classes("poser-icon poser-remove poser-list-remove").tooltip("Remove")
            remove.on("click.stop", lambda: self.lists.remove(self))

    def _rebuild(self) -> None:
        """A row per child, in order, the page's row of its settings; the list is as high as its rows, not padded to
        whole grid rows."""
        unbind_all(self.card_controls)
        self.container.clear()
        items = self.settings_list.items()
        self.rows = [child_id for child_id, _, _ in items]
        with self.container:
            for child_id, kind, child in items:
                self.build_card(child_id, member_label(kind), child, lambda child_id=child_id: self._buttons(child_id),
                                self.card_controls)

    def _buttons(self, child_id: str) -> None:
        """A row's eye, then its remove, last."""
        self._eye(child_id)
        self._remove_icon(child_id)

    def _eye(self, child_id: str) -> None:
        """A row's eye, which turns its child on or off; greyed and still when the list is locked."""
        enabled: bool = self.settings_list.is_enabled(child_id)
        icon = eye(enabled).tooltip("Shown")
        if self.locked:
            icon.classes(add="poser-off")
            icon.on("click.stop", lambda: None)
        else:
            icon.on("click.stop", lambda: self._enable(child_id, not enabled))

    def _remove_icon(self, child_id: str) -> None:
        """A row's remove; none when the list is locked."""
        if self.locked:
            return
        remove = ui.icon("close").classes("poser-icon poser-remove").tooltip("Remove")
        remove.on("click.stop", lambda: self._remove(child_id))

    def _changed(self, _change: ListChange) -> None:
        self._rebuild()
        self.lists.changed()

    # -- what the user does ----------------------------------------------------------

    def _remove(self, child_id: str) -> None:
        if child_id in self.settings_list.ids():
            self.settings_list.remove(child_id)

    def _enable(self, child_id: str, enabled: bool) -> None:
        if child_id in self.settings_list.ids():
            self.settings_list.set_enabled(child_id, enabled)

    def _moved(self, old: int, new: int) -> None:
        """A row dragged from *old* to *new*."""
        ids: list[str] = self.settings_list.ids()
        if old == new or not (0 <= old < len(ids) and 0 <= new < len(ids)):
            return
        self.settings_list.move(ids[old], new)

    def _carried(self, index: int, list_id: int, new: int) -> None:
        """Its row at *index* dragged into the list with container *list_id*, at *new*: the child moves there with its
        id, its settings and whether it is on; a locked or unknown list takes nothing and both rebuild."""
        target: LayerList | None = self.lists.find(list_id)
        ids: list[str] = self.settings_list.ids()
        if target is None or target.locked or not 0 <= index < len(ids):
            self._rebuild()
            if target is not None:
                target._rebuild()
            return
        child_id: str = ids[index]
        kind: Enum = self.settings_list.kind_of(child_id)
        enabled: bool = self.settings_list.is_enabled(child_id)
        child: BaseSettings = self.settings_list.remove(child_id)
        target.settings_list.insert(child_id, kind, child, new, enabled)

    def insert(self, kind: str, index: int) -> None:
        """A new child of *kind* at *index*, the end when *index* is past it."""
        self.settings_list.add(kind, index)

    def show_use(self, *, new: bool, hidden: bool) -> None:
        """Shown as the new list, one box that takes a dropped chip, or hidden, or as itself."""
        element: ui.element = self.box.element
        element.classes(add="poser-layer-group--new") if new else element.classes(remove="poser-layer-group--new")
        element.classes(add="poser-layer-group--hidden") if hidden else element.classes(
            remove="poser-layer-group--hidden")

    def unbind(self) -> None:
        """End the bind: the client is gone."""
        self.settings_list.on_change.remove_callback(self._changed)
        unbind_all(self.card_controls)
        if self.switch is not None:
            self.switch.unbind()
        if self in self.lists.lists:
            self.lists.lists.remove(self)
