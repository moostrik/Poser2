"""The page: the panel's header, file button, pinned fields, tabs and cards, built from a settings tree.

Every function builds its part inside the current NiceGUI page context, for one client; what the
panel remembers between page loads lives in the `PanelState` they are given. The page's stylesheet
and script are the static files in `static/`, served under `STATIC_URL`.
"""

from __future__ import annotations

import json
import logging
from functools import partial
from pathlib import Path
from typing import Any, Callable, NamedTuple

from nicegui import ui

from modules.utils import LogRingBuffer
from modules.settings import BaseSettings, Field, Access, Group, GroupList, SettingsList, SettingsStore, Widget

from .controls import ICON_BUTTON, LAYER_LIST_SPAN, LISTS, ActionButton, Bound, Control, Foldable, GroupActivity, GroupBox, LayerRow, ListFold, PinnedReadout, build_control, build_entry, control_class, generate_label, unbind_all
from .address_button import address_button
from .log_drawer import LOG_DRAWER_DEFAULT_HEIGHT, build_log_drawer
from .dialog import ROLE_CLASSES, ActionRole, confirm
from .file_button import file_button
from .preset_button import preset_button
from .presets import Presets
from .layer_list import LayerList, LayerLists
from .settings_file import SettingsFile
from .marks import Marks
from .state import PanelState

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_URL = "/panel"
GUTTER = 8          # px between two columns of the grid, as panel.css has it
NARROW = 560        # px, the width under which a group's grid has 4 columns, as panel.css has it


class HideToggle(NamedTuple):
    """A toggle of a tab: hides the fields of one access type."""
    icon: str
    key: str        # the state key within the tab
    css: str        # the class on the tab's panel that hides the fields
    tooltip: str
    default: bool   # hidden until the state says otherwise


TOGGLES = [
    HideToggle("construction",  "__hide_init__",     "hide-init",     "Init fields",     True),
]


# -- the settings tree -------------------------------------------------------------------

def has_visible_content(settings: BaseSettings) -> bool:
    """Whether a settings instance holds a visible field, an action or a child with one."""
    if any(f.visible for f in settings.fields.values()):
        return True
    if settings.actions:
        return True
    return any(has_visible_content(c) for c in settings.children.values())


class TabEntry(NamedTuple):
    """One tab: its path from the root, which is its state key, and its settings."""
    path: str
    settings: BaseSettings


def tab_entries(root: BaseSettings) -> list[TabEntry]:
    """The tabs: the children of the root's children (the setup's), in order; only those with visible content."""
    return [TabEntry(f"{group}.{name}", child)
            for group, groups in root.children.items()
            for name, child in groups.children.items() if has_visible_content(child)]


# -- groups ------------------------------------------------------------------------------

def body(settings: BaseSettings, controls: list[Bound], state: PanelState, *, marks: Marks, presets: Presets,
         depth: int, expansions: list[Foldable], path: str) -> None:
    """One settings instance's content, in the current slot: its fields in blocks, its group lists as layer lists,
    then a group per child with visible content.

    *depth* counts from the nearest container, a tab or a layer's card: its children are group boxes a step lighter
    at each depth. A field's `block` starts a block, a wrapping row of its fields; the fields before the
    first one are a block too. *controls* collects the bound controls, to unbind when the client is gone,
    *expansions* the groups, for the expand/collapse-all buttons. A list's fold state is kept as a group's, open at
    first. *marks* are the client's unsaved marks, and its tree.
    """
    with ui.column().classes("poser-body w-full"):
        fields = [(name, field) for name, field in settings.fields.items() if field.visible]
        places: dict[str, ListPlace] = {name: place for name, child in settings.children.items()
                                        if (place := _list_place(name, settings, child, path)) is not None}
        if fields:
            with ui.element("div").classes("poser-fields w-full"):
                block: ui.element | None = None
                for name, field in fields:
                    if block is None or field.block:
                        block = ui.element("div").classes("poser-block")
                    with block:
                        control = build_entry(settings, name, field, list_fold(field, state, path, name))
                    if control.title_label is not None:
                        marks.add(control.title_label, settings, name)
                    if control.bound:
                        controls.append(control)
        if places:
            _layer_lists(list(places.values()), controls, state, marks=marks, presets=presets, path=path,
                         depth=depth)

        for name, child in settings.children.items():
            group = getattr(type(settings), name, None)
            if not has_visible_content(child) or name in places:
                continue
            description: str = group.description if isinstance(group, Group) else ""
            active_when = group.active_when if isinstance(group, Group) else None
            group_box(name, child, controls, state, marks=marks, presets=presets, depth=depth, expansions=expansions,
                      path=path, description=description, parent=settings if active_when is not None else None,
                      active_when=active_when)


class ListPlace(NamedTuple):
    """A group list as the page shows it: its title, the instance whose bool field *switch* is shown at the title's
    right, its state key and its tree path."""
    settings_list: SettingsList
    label: str
    owner: BaseSettings
    switch: str | None
    description: str
    key: str
    path: str


def _list_place(name: str, parent: BaseSettings, child: BaseSettings, path: str) -> ListPlace | None:
    """How *parent*'s child *name* shows as a layer list: a group list itself, or a group of the switch its one group
    list names and that list, titled with the group's name; None for any other child."""
    key: str = PanelState.card_key(path, name)
    declared = getattr(type(parent), name, None)
    if isinstance(child, SettingsList) and isinstance(declared, GroupList):
        return ListPlace(child, generate_label(name), parent, declared.switch, declared.description, key, key)
    lists = [(list_name, getattr(type(child), list_name, None), grand) for list_name, grand in child.children.items()]
    if len(lists) != 1 or not isinstance(lists[0][2], SettingsList) or not isinstance(lists[0][1], GroupList):
        return None
    list_name, group_list, settings_list = lists[0]
    assert isinstance(group_list, GroupList) and isinstance(settings_list, SettingsList)
    visible: list[str] = [field_name for field_name, field in child.fields.items() if field.visible]
    if group_list.switch is None or visible != [group_list.switch]:
        return None
    return ListPlace(settings_list, generate_label(name), child, group_list.switch, group_list.description, key,
                     PanelState.card_key(key, list_name))


def _layer_lists(places: list[ListPlace], controls: list[Bound], state: PanelState, *, marks: Marks,
                 presets: Presets, path: str, depth: int) -> None:
    """The chip row and the layer lists of one instance's group lists (`layer_list.LayerLists`), in a block of the
    current grid, each a group box at *depth*; each list's fold kept as a group's, and its title marked while a value
    under it is unsaved."""
    lists = LayerLists(places[0].settings_list)
    with ui.element("div").classes("poser-fields w-full"):
        lists.build_chips()     # on a line of its own above the layer lists
        block = ui.element("div").classes("poser-block")
    with block:
        for place in places:
            with ui.element("div").classes("poser-field poser-layer-list").style(
                    f"--span: {LAYER_LIST_SPAN}") as entry:
                if place.description:
                    entry.props["data-description"] = place.description
                fold = ListFold(state.card_open(place.key, default=True),
                                lambda open, key=place.key: state.set_card_open(key, open))
                layer_list = LayerList(place.settings_list, place.label,
                                       partial(_child_card, state=state, marks=marks, presets=presets,
                                               path=place.path), lists,
                                       owner=place.owner, switch=place.switch, description=place.description,
                                       fold=fold, depth=depth)
            if layer_list.title_label is not None:
                marks.add(layer_list.title_label, place.settings_list)
            controls.append(layer_list)


def _child_card(child_id: str, label: str, settings: BaseSettings, header: Callable[[], None], controls: list[Bound],
                *, state: PanelState, marks: Marks, presets: Presets, path: str) -> None:
    """A group list's child's row (`layer_list.LayerCard`): the layer's row of its settings, kept by its id."""
    layer_row(child_id, settings, controls, state, marks=marks, presets=presets, path=path, header=header, label=label)


def list_fold(field: Field, state: PanelState, path: str, name: str) -> ListFold | None:
    """A list's fold: open unless the state says folded, and every fold kept; None for any other field."""
    if not issubclass(control_class(field), LISTS):
        return None
    key: str = state.card_key(path, name)
    return ListFold(state.card_open(key, default=True), lambda open: state.set_card_open(key, open))


def group_box(name: str, settings: BaseSettings, controls: list[Bound], state: PanelState, *, marks: Marks,
              presets: Presets, depth: int, expansions: list[Foldable], path: str, description: str = "",
              parent: BaseSettings | None = None,
              active_when: tuple[str, Any] | None = None) -> None:
    """One settings instance as a group (`controls.GroupBox`), a step lighter at each *depth*; its name in the top line, its group's `description`
    as the name's tooltip, its body inside, greyed and locked when it is inactive; a button that opens or folds it and the
    groups inside; a highlighter icon picks its highlight; a group that takes presets has the preset icon after its
    line (`preset_button`). The state remembers whether it is open and its
    highlight. A group with `active_when` follows the named
    field of its *parent* (`controls.GroupActivity`): its body is built again, greyed and locked or live, at each
    change."""
    key = state.card_key(path, name)
    inner: list[Foldable] = []
    tree_path: str = marks.path(settings)
    title_end = (partial(preset_button, presets, tree_path, generate_label(name))
                 if SettingsStore.takes_presets(marks.root, tree_path) else None)
    box = GroupBox(generate_label(name), open=state.card_open(key), description=description, depth=depth,
                   highlight=state.highlight(key), on_highlight=lambda highlight: state.set_highlight(key, highlight),
                   on_fold=lambda open: state.set_card_open(key, open),
                   on_all=lambda: fold_all([box, *inner]), title_end=title_end)
    box.element.classes("w-full" + (" poser-inactive" if settings.inactive else ""))
    marks.add(box.title, settings)
    expansions.append(box)
    if parent is None or active_when is None:
        with box.body:
            body(settings, controls, state, marks=marks, presets=presets, depth=depth + 1, expansions=inner, path=key)
        expansions.extend(inner)
        return

    def build(inactive: bool) -> None:
        box.element.classes(add="poser-inactive") if inactive else box.element.classes(remove="poser-inactive")
        unbind_all(activity.controls)
        box.body.clear()
        inner.clear()
        with box.body:
            body(settings, activity.controls, state, marks=marks, presets=presets, depth=depth + 1, expansions=inner,
                 path=key)
        expansions.extend(inner)

    activity = GroupActivity(parent, settings, active_when, build)
    controls.append(activity)
    activity.show(activity.shown)


def fold_all(groups: list[Foldable]) -> None:
    """Open every group of *groups*, or, when they are all open, fold them all; a group that is gone (a layer list
    builds its rows again) leaves the list."""
    groups[:] = [group for group in groups if not group.is_deleted]
    if all(group.is_open for group in groups):
        for group in reversed(groups):
            group.close()
    else:
        for group in groups:
            group.open()


def layer_row(name: str, settings: BaseSettings, controls: list[Bound], state: PanelState, *, marks: Marks,
              presets: Presets, path: str, header: Callable[[], None] | None = None,
              label: str | None = None) -> None:
    """A layer's row (`controls.LayerRow`): its name, a `tune` icon that opens all its settings in an overlay
    (`overlay`), then what `header` builds (its eye and its remove); greyed when the layer is inactive. A layer without visible
    settings has no `tune` icon. *label* is its text, else its name's."""
    text: str = label if label is not None else generate_label(name)

    def icons() -> None:
        if has_visible_content(settings):
            overlay(settings, controls, state, marks=marks, presets=presets, path=state.card_key(path, name))
        if header is not None:
            header()

    row = LayerRow(text, icons)
    marks.add(row.title, settings)
    if settings.inactive:
        row.element.classes("poser-inactive")


def overlay(settings: BaseSettings, controls: list[Bound], state: PanelState, *, marks: Marks, presets: Presets,
            path: str) -> None:
    """A layer's settings in an overlay, in the current slot, the layer's row: a `tune` icon that opens and closes it
    under the row and as wide as it (Quasar's `target` and `fit`), its fields and groups alone, built as in a tab. It
    stays open while its controls are used and closes on a click outside it or on Escape."""
    row = ui.context.slot.parent
    with ui.icon("o_tune").classes("poser-icon").tooltip("Settings") as icon:
        with ui.menu().props(f'target="#c{row.id}" fit anchor="bottom left" self="top left" no-parent-event no-focus '
                             'no-refocus').classes("poser-overlay poser-tab") as menu:
            body(settings, controls, state, marks=marks, presets=presets, depth=0, expansions=[], path=path)
    icon.on("click.stop", menu.toggle)
    marks.add(icon, settings)


# -- the header --------------------------------------------------------------------------

def head(name: str) -> None:
    """The page's stylesheet and script, the overlay the script shows while the server is gone, the spans that grow to
    fit their content, a field's description on a tap on a phone and a cut-off
    text's title."""
    ui.add_head_html(
        f'<link rel="stylesheet" href="{STATIC_URL}/panel.css">'
        f'<script src="{STATIC_URL}/panel.js"></script>'
        f"<script>panel.installShutdownOverlay({_js(name)}, {_js(LOG_DRAWER_DEFAULT_HEIGHT)});"
        f"panel.fitSpans({GUTTER}, {NARROW});panel.showDescriptions();"
        "panel.titleCutText();</script>"
    )


def _js(value: str) -> str:
    """*value* as a JavaScript string literal that cannot close a script element."""
    return json.dumps(value).replace("</", "<\\/")


def header(files: list[SettingsFile], state: PanelState, *, name: str, port: int,
           on_exit: Callable[[], None] | None, toggle_log: list[Callable[[], None]]) -> None:
    """One row at the row height: the file button of every part at the left, where an app's File menu sits; the app's
    name in the center; at the right the log and the address, then a divider and the off button, which asks first on a
    touch screen.

    *toggle_log* is filled by the caller once the log drawer exists, since the drawer is built
    outside the header.
    """
    # Both sides grow alike, so the name sits in the row's center
    with ui.row().classes("poser-header-row w-full items-center no-wrap gap-1"):
        with ui.row().classes("flex-1 basis-0 min-w-0 items-center no-wrap gap-1"):
            if files:
                file_button(files)

        ui.label(name).classes("poser-header-title truncate")

        with ui.row().classes("flex-1 basis-0 min-w-0 items-center no-wrap gap-1 justify-end"):
            ui.button(icon="o_terminal", on_click=lambda: toggle_log[0]() if toggle_log else None, color=None).props(
                ICON_BUTTON).classes("poser-icon-button").tooltip("Log panel")
            address_button(state, port)
            if on_exit:
                async def stop() -> None:
                    await ui.run_javascript("showShutdownScreen()")
                    on_exit()

                ask = confirm("Stop the app?", "Stop")

                async def do_exit() -> None:
                    if await ui.run_javascript("matchMedia('(pointer: coarse)').matches"):
                        ask(stop)
                    else:
                        await stop()
                ui.element("div").classes("poser-header-divider")
                ui.button(icon="o_power_settings_new", on_click=do_exit, color=None).props(ICON_BUTTON).classes(
                    f"poser-icon-button {ROLE_CLASSES[ActionRole.DESTRUCTIVE]}").tooltip("Stop the app")


def cam_ids(root: BaseSettings) -> dict[int, str]:
    """The camera each settings instance is of, by the instance's `id`: those of a `cam_<id>` group and below it; none
    in an app with one camera."""
    found: dict[int, str] = {}

    def walk(settings: BaseSettings, cam_id: str | None) -> None:
        if cam_id is not None:
            found[id(settings)] = cam_id
        for name, child in settings.children.items():
            walk(child, name.removeprefix("cam_") if name.removeprefix("cam_").isdigit() else cam_id)

    walk(root, None)
    return found if len(set(found.values())) > 1 else {}


def pinned_bar(root: BaseSettings, controls: list[Bound], state: PanelState) -> None:
    """The pinned fields of the whole tree above the tabs, scaled down: a row of what can be changed and a row of what
    can only be read, the lights first; each in the order of the panel's cards. A pinned field that is not `visible` is in the bar alone. Nothing when nothing is pinned."""
    fields: list[tuple[BaseSettings, str, Field]] = []
    actions: list[tuple[BaseSettings, str, Field]] = []

    def collect(settings: BaseSettings, path: str) -> None:
        for name, field in settings.fields.items():
            # a button is in `fields` too; it goes to the actions only
            if field.pinned is not None and field.widget is not Widget.button:
                fields.append((settings, name, field))
        for name, field in settings.actions.items():
            if field.pinned is not None:
                actions.append((settings, name, field))
        for name, child in settings.children.items():
            card: str = state.card_key(path, name)
            group = getattr(type(settings), name, None)
            if not isinstance(group, Group) or group.pinned:
                collect(child, card)

    collect(root, "")
    if not fields and not actions:
        return

    inputs = [p for p in fields if p[2].access is Access.EDIT]
    readouts = [p for p in fields if p[2].access in (Access.DISPLAY, Access.INIT)]
    ids: dict[int, str] = cam_ids(root)
    readouts.sort(key=lambda p: p[2].widget is not Widget.status)   # stable: tree order otherwise
    # The frame follows the bar's scaled height (see .poser-pinned in panel.css).
    ui.add_head_html("<script>panel.watchPinnedFrame();</script>")
    with ui.element("div").classes("poser-pinned-frame w-full mt-2"), \
            ui.column().classes("poser-pinned gap-2 poser-box px-3 py-2"):
        if inputs or actions:
            with ui.row().classes("w-full gap-2 flex-wrap items-end"):
                for settings, name, field in inputs:
                    with ui.element("div").classes("poser-pinned-item"):
                        control = build_control(settings, name, field)
                    if control.bound:
                        controls.append(control)
                for settings, name, field in actions:
                    ActionButton(settings, name, field)
        if readouts:
            _readout_row(readouts, controls, ids)


def _readout_row(readouts: list[tuple[BaseSettings, str, Field]], controls: list[Bound], ids: dict[int, str]) -> None:
    """A row of the pinned bar: each read-only field's status badge or chip, a camera's with its id (`cam_ids`)."""
    with ui.row().classes("w-full gap-3 flex-wrap items-center"):
        for settings, name, field in readouts:
            if field.widget is Widget.status:
                controls.append(build_control(settings, name, field))
            else:
                controls.append(PinnedReadout(settings, name, field, ids.get(id(settings))))


# -- the tabs ----------------------------------------------------------------------------

class TabBar:
    """The tabs of one client and, at the right of their row, their toolbar: the active tab's preset icon when it takes
    presets (`preset_button`), then the init toggle and expand/collapse-all, which act on the active tab. The state remembers the active tab and each tab's toggles. A tab's name is marked while a
    value in it differs from its file (`Marks`)."""

    def __init__(self, entries: list[TabEntry], state: PanelState, marks: Marks, presets: Presets) -> None:
        self.state = state
        self.active = state.active_tab([entry.path for entry in entries])
        self.panels: dict[str, ui.tab_panel] = {}
        self.expansions: dict[str, list[Foldable]] = {}
        self.tab_of: dict[str, ui.tab] = {}
        self.buttons: dict[HideToggle, ui.button] = {}
        self.preset_icons: dict[str, ui.icon] = {}

        with ui.row().classes("w-full items-center no-wrap gap-1"):
            with ui.tabs().classes("flex-1 min-w-0 poser-page rounded").props(
                    "dense no-caps align=left outside-arrows mobile-arrows") as self.tabs:
                for entry in entries:
                    tab = ui.tab(entry.path, label=generate_label(entry.path.rsplit(".", 1)[-1]))
                    tab.on("click", partial(self.select, entry.path))
                    self.tab_of[entry.path] = tab
                    marks.add_tab(tab, entry.path, marks.files.get(entry.path.rsplit(".", 1)[-1]))
            for entry in entries:
                if SettingsStore.takes_presets(marks.root, entry.path):
                    self.preset_icons[entry.path] = preset_button(
                        presets, entry.path, generate_label(entry.path.rsplit(".", 1)[-1]))
            for toggle in TOGGLES:
                self.buttons[toggle] = ui.button(icon=toggle.icon, on_click=partial(self.toggle, toggle),
                                                 color=None).props(ICON_BUTTON).classes("poser-icon-button").tooltip(
                    toggle.tooltip)
            ui.button(icon="unfold_more", on_click=self.toggle_all, color=None).props(ICON_BUTTON).classes(
                "poser-icon-button").tooltip("Expand / Collapse All")
        self.show_toggles()
        ui.add_head_html("<script>panel.keepTabScroll();</script>")   # each tab keeps its scroll position

    def panels_for(self, entries: list[TabEntry], controls: list[Bound], marks: Marks, presets: Presets) -> None:
        """The tab panels, one per entry, each holding its settings' body with the tab's hidden
        types applied; the active tab's panel is shown."""
        with ui.tab_panels(self.tabs, value=self.tab_of[self.active]).classes("w-full poser-tab rounded"):
            for name, settings in entries:
                with ui.tab_panel(self.tab_of[name]) as panel:
                    for toggle in TOGGLES:
                        if self.state.hidden(name, toggle.key, toggle.default):
                            panel.classes(add=toggle.css)
                    expansions: list[Foldable] = []
                    body(settings, controls, self.state, marks=marks, presets=presets, depth=0, expansions=expansions,
                         path=name)
                self.panels[name] = panel
                self.expansions[name] = expansions

    def select(self, name: str) -> None:
        """A tab was clicked: remember it and show its toggles."""
        self.state.set_active_tab(name)
        self.active = name
        self.show_toggles()

    def show_toggles(self) -> None:
        """The toggle buttons as the active tab has them: grey when hiding; the active tab's preset icon alone."""
        for path, icon in self.preset_icons.items():
            icon.set_visibility(path == self.active)
        for toggle, button in self.buttons.items():
            # the brand color is Quasar's !important class, so a hiding toggle drops it for the faint text
            if self.state.hidden(self.active, toggle.key, toggle.default):
                button.props(remove="color").classes(add="poser-off")
            else:
                button.props("color=primary").classes(remove="poser-off")

    def toggle(self, toggle: HideToggle) -> None:
        """Flip one toggle of the active tab, on its panel and in the state."""
        panel = self.panels.get(self.active)
        if panel is None:
            return
        hidden = not self.state.hidden(self.active, toggle.key, toggle.default)
        self.state.set_hidden(self.active, toggle.key, hidden)
        if hidden:
            panel.classes(add=toggle.css)
        else:
            panel.classes(remove=toggle.css)
        self.show_toggles()

    def toggle_all(self) -> None:
        """Open every group of the active tab, at every level, or fold them all when they are all open."""
        expansions = self.expansions.get(self.active)
        if expansions:
            fold_all(expansions)


# -- the page ----------------------------------------------------------------------------

def unbind(controls: list[Bound]) -> None:
    """Unbind a gone client's controls from the mirror."""
    for control in controls:
        control.unbind()
    logger.info("Panel client closed: %d controls unbound", len(controls))
    controls.clear()


def build_page(root: BaseSettings, state: PanelState, *, name: str, port: int,
               on_exit: Callable[[], None] | None, log_buffer: LogRingBuffer | None,
               files: dict[str, SettingsFile], presets: Presets) -> int:
    """Build the panel page for one client inside the current NiceGUI page context.

    Returns the number of bound controls. *on_exit* is called by the exit button; *log_buffer*
    feeds the log drawer; *files* are the parts' settings files, by part; *presets* the groups' presets."""
    controls: list[Bound] = []    # the bound controls of this client
    ui.context.client.on_delete(partial(unbind, controls))     # before the build, which can fail halfway
    marks = Marks(root, files)
    ui.context.client.on_delete(marks.unbind)
    head(name)
    entries = tab_entries(root)
    toggle_log: list[Callable[[], None]] = []

    with ui.column().classes("poser-header w-full sticky top-0 z-50 poser-page gap-2 px-3 pb-2"):
        header(list(files.values()), state, name=name, port=port, on_exit=on_exit, toggle_log=toggle_log)
        pinned_bar(root, controls, state)
        if entries:
            tab_bar = TabBar(entries, state, marks, presets)
        else:
            ui.label("No settings registered.")

    # The log drawer is a fixed element at the page's top level, outside the header.
    _, toggle = build_log_drawer(log_buffer)
    toggle_log.append(toggle)

    if entries:
        tab_bar.panels_for(entries, controls, marks, presets)
    return len(controls)
