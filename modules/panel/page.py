"""The page: the panel's header, file buttons, pinned fields, tabs and cards, built from a settings tree.

Every function builds its part inside the current NiceGUI page context, for one client; what the
panel remembers between page loads lives in the `PanelState` they are given. The page's stylesheet
and script are the static files in `static/`, served under `STATIC_URL`.
"""

from __future__ import annotations

import json
import logging
import socket
from functools import partial
from pathlib import Path
from typing import Callable, NamedTuple

from nicegui import ui

from modules.utils import LogRingBuffer
from modules.settings import SETUP, BaseSettings, Field, Access, Group, Widget

from .controls import ActionButton, Control, Foldable, GroupBox, Layers, PinnedReadout, build_control, build_entry, card_row, generate_label
from .log_drawer import LOG_DRAWER_DEFAULT_HEIGHT, build_log_drawer
from .file_button import confirm, file_button
from .settings_file import SettingsFile
from .state import PanelState

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_URL = "/panel"
COLUMN_MIN = 174    # px, the narrowest column of the grid
BLOCK_GAP = 16      # px between two blocks, as panel.css has it


class HideToggle(NamedTuple):
    """One of the three toggles of a tab: hides the fields of one access type."""
    icon: str
    key: str        # the state key within the tab
    css: str        # the class on the tab's panel that hides the fields
    tooltip: str
    default: bool   # hidden until the state says otherwise


TOGGLES = [
    HideToggle("construction",  "__hide_init__",     "hide-init",     "Init fields",     True),
    HideToggle("monitor_heart", "__hide_feedback__", "hide-feedback", "Feedback fields", False),
    HideToggle("tune",          "__hide_input__",    "hide-input",    "Input fields",    False),
]

ADVANCED_KEY = "__advanced__"   # the state key, within a group's, of its advanced line


# -- the settings tree -------------------------------------------------------------------

def has_visible_content(settings: BaseSettings) -> bool:
    """Whether a settings instance holds a visible field, an action or a child with one."""
    if any(f.visible for f in settings.fields.values()):
        return True
    if settings.actions:
        return True
    return any(has_visible_content(c) for c in settings.children.values())


def advanced_count(settings: BaseSettings) -> int:
    """The visible advanced fields of a settings instance's own, not its children's: what its advanced line shows."""
    return sum(1 for field in settings.fields.values() if field.visible and field.advanced)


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

def body(settings: BaseSettings, controls: list[Control], state: PanelState, *,
         depth: int, expansions: list[Foldable], path: str, layers: Layers | None = None) -> None:
    """One settings instance's content, in the current slot: its fields in blocks, the line of its advanced fields
    when it has any, then a group per child with visible content but a child of layers (`Group(layers=True)`).

    *depth* counts from the nearest container, a tab or a layer's card: its own children are group boxes, deeper
    ones sections. A field's `block` starts a block, a wrapping row of its label and fields; the fields before the
    first one are a block too. *controls* collects the bound controls, to unbind when the client is gone,
    *expansions* the groups, for the expand/collapse-all buttons; *layers* what the layer lists show in their rows,
    its own child of layers or else its card's.
    """
    for name, child in settings.children.items():
        group = getattr(type(settings), name, None)
        if isinstance(group, Group) and group.layers:
            layers = Layers(child, partial(_layer_card, state=state, path=state.card_key(path, name),
                                           expansions=expansions))
    with ui.column().classes("poser-body w-full"):
        fields = [(name, field) for name, field in settings.fields.items() if field.visible]
        if fields:
            with ui.element("div").classes("poser-fields w-full") as blocks:
                block: ui.element | None = None
                for name, field in fields:
                    if block is None or field.block is not None:
                        block = ui.element("div").classes("poser-block")
                        if field.block:
                            with block:
                                ui.label(field.block).classes("poser-block-label")
                    with block:
                        control = build_entry(settings, name, field, layers)
                    if control.bound:
                        controls.append(control)
            count: int = advanced_count(settings)
            if count:
                _advanced_line(blocks, count, state, state.card_key(path, ADVANCED_KEY))

        for name, child in settings.children.items():
            group = getattr(type(settings), name, None)
            if has_visible_content(child) and not (isinstance(group, Group) and group.layers):
                description: str = group.description if isinstance(group, Group) else ""
                group_box(name, child, controls, state, depth=depth, expansions=expansions, path=path,
                          description=description, layers=layers)


def _advanced_line(blocks: ui.element, count: int, state: PanelState, key: str) -> None:
    """The line under a group's fields that shows or hides its *count* advanced fields in place, in *blocks*; the
    state remembers whether they are shown."""
    shown: list[bool] = [state.card_open(key)]
    with ui.row().classes("poser-advanced-line items-center no-wrap gap-1") as line:
        ui.label(f"Advanced ({count})")
        arrow = ui.icon("expand_more").classes("poser-group-arrow")

    def show() -> None:
        if shown[0]:
            blocks.classes(add="poser-show-advanced")
            arrow.classes(remove="poser-arrow-closed")
        else:
            blocks.classes(remove="poser-show-advanced")
            arrow.classes(add="poser-arrow-closed")

    def toggle() -> None:
        shown[0] = not shown[0]
        state.set_card_open(key, shown[0])
        show()

    line.on("click", toggle)
    show()


def group_box(name: str, settings: BaseSettings, controls: list[Control], state: PanelState, *,
              depth: int, expansions: list[Foldable], path: str, description: str = "",
              layers: Layers | None = None) -> None:
    """One settings instance as a group (`controls.GroupBox`): a group box at *depth* 0, a section deeper; its name in
    the title line, its group's `description` as the name's tooltip, its body inside, greyed and locked when it is
    inactive; with groups inside, a button that opens or folds them all. The state remembers whether it is open."""
    key = state.card_key(path, name)
    inner: list[Foldable] = []
    holds_groups: bool = any(has_visible_content(child) for child in settings.children.values())
    box = GroupBox(generate_label(name), open=state.card_open(key), description=description, section=depth > 0,
                   on_fold=lambda open: state.set_card_open(key, open),
                   on_all=(lambda: fold_all([box, *inner])) if holds_groups else None)
    box.element.classes("w-full" + (" poser-inactive" if settings.inactive else ""))
    expansions.append(box)
    with box.body:
        body(settings, controls, state, depth=depth + 1, expansions=inner, path=key, layers=layers)
    expansions.extend(inner)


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


def _layer_card(name: str, settings: BaseSettings | None, header: Callable[[], None], controls: list[Control], *,
                state: PanelState, path: str, expansions: list[Foldable]) -> None:
    """A layer's card, a row of a layer list: `header` builds the rest of its header; a layer without settings is
    the header alone (`controls.CardBuilder`). *expansions* are the tab's, which take the card and its groups."""
    if settings is None:
        card_row(generate_label(name), header, foldable=False).classes("w-full rounded poser-layer-card")
        return
    card(name, settings, controls, state, path=path, header=header, expansions=expansions)


def card(name: str, settings: BaseSettings, controls: list[Control], state: PanelState, *,
         path: str, expansions: list[Foldable], header: Callable[[], None] | None = None) -> None:
    """A layer row's settings as a collapsible card, a container as a tab is: a header with its name, what `header`
    builds, and, when it holds groups, an expand/collapse-all button; its body inside, its children as group boxes,
    greyed and locked when it is inactive. The state remembers whether it is open.
    """
    key = state.card_key(path, name)
    inner: list[Foldable] = []

    def rest_of_header() -> None:
        if header is not None:
            header()
        if any(has_visible_content(child) for child in settings.children.values()):
            button = ui.button(icon="unfold_more", on_click=lambda: fold_all([fold, *inner])).props(
                "dense flat round size=xs"
            ).tooltip("Expand / Collapse All")
            button.on("click.stop", lambda: None)   # the click does not toggle the card itself

    exp = card_row(generate_label(name), rest_of_header, open=state.card_open(key)).classes(
        "w-full rounded poser-layer-card" + (" poser-inactive" if settings.inactive else ""))
    exp.on("show", lambda: state.set_card_open(key, True))
    exp.on("hide", lambda: state.set_card_open(key, False))
    fold = CardFold(exp)

    with exp:
        body(settings, controls, state, depth=0, expansions=inner, path=key)
    expansions.extend([fold, *inner])


class CardFold:
    """A layer's card (`ui.expansion`) as a `Foldable`."""

    def __init__(self, expansion: ui.expansion) -> None:
        self.expansion = expansion

    @property
    def is_open(self) -> bool:
        return bool(self.expansion.value)

    @property
    def is_deleted(self) -> bool:
        return self.expansion.is_deleted

    def open(self) -> None:
        self.expansion.open()

    def close(self) -> None:
        self.expansion.close()


# -- the header --------------------------------------------------------------------------

def local_ips() -> list[str]:
    """All non-loopback IPv4 addresses of this machine."""
    try:
        hostname = socket.gethostname()
        _, _, ips = socket.gethostbyname_ex(hostname)
        return [ip for ip in ips if not ip.startswith("127.") and not ip.startswith("169.254.")]
    except OSError:
        return []


def head(title: str) -> None:
    """The page's stylesheet and script, the overlay the script shows while the server is gone, the Shift step of the
    number boxes, the grid's columns, a field's description on a tap on a phone and a cut-off text's title."""
    ui.add_head_html(
        f'<link rel="stylesheet" href="{STATIC_URL}/panel.css">'
        f'<script src="{STATIC_URL}/panel.js"></script>'
        f"<script>panel.installShutdownOverlay({_js(title)}, {_js(LOG_DRAWER_DEFAULT_HEIGHT)});"
        f"panel.installShiftStep();panel.watchColumns({COLUMN_MIN}, {BLOCK_GAP});panel.showDescriptions();"
        "panel.titleCutText();</script>"
    )


def _js(value: str) -> str:
    """*value* as a JavaScript string literal that cannot close a script element."""
    return json.dumps(value).replace("</", "<\\/")


def header(setup: SettingsFile | None, *, title: str, port: int, on_exit: Callable[[], None] | None,
           toggle_log: list[Callable[[], None]]) -> None:
    """One line: the title, the setup's file button, the log and connection buttons and the off button, which asks
    first on a touch screen.

    *toggle_log* is filled by the caller once the log drawer exists, since the drawer is built
    outside the header.
    """
    with ui.row().classes("w-full items-center no-wrap gap-1"):
        if title:
            ui.label(title).classes("text-2xl font-bold")

        with ui.row().classes("flex-1 min-w-0 items-center no-wrap justify-center"):
            if setup is not None:
                file_button(setup)

        ui.button(icon="terminal", on_click=lambda: toggle_log[0]() if toggle_log else None).props(
            "dense flat"
        ).tooltip("Log panel")

        connection = ui.button(icon="lan").props("dense flat").tooltip("Connection info")
        with connection:
            with ui.menu().props('anchor="bottom middle" self="top middle"'):
                with ui.card().classes("gap-1").props("flat"):
                    ui.label("Connect").classes("text-base font-bold")
                    ui.separator()
                    links = ui.column().classes("gap-0")
                    url = f"http://localhost:{port}"
                    ui.link(url, url, new_tab=True).classes("text-sm")

        loaded = [False]

        def add_ip_links() -> None:
            """The machine's addresses, looked up at the first click: the lookup can take a moment."""
            if loaded[0]:
                return
            loaded[0] = True
            with links:
                for ip in local_ips():
                    url = f"http://{ip}:{port}"
                    ui.link(url, url, new_tab=True).classes("text-sm")

        connection.on("click", add_ip_links)

        if on_exit:
            async def stop() -> None:
                await ui.run_javascript("showShutdownScreen()")
                on_exit()

            ask = confirm("Stop the app?", "Stop", color="negative")

            async def do_exit() -> None:
                if await ui.run_javascript("matchMedia('(pointer: coarse)').matches"):
                    ask(stop)
                else:
                    await stop()
            ui.button(icon="power_settings_new", on_click=do_exit).props(
                "dense flat color=negative"
            ).tooltip("Exit application")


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


def pinned_bar(root: BaseSettings, controls: list[Control], state: PanelState) -> None:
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

    inputs = [p for p in fields if p[2].access in (Access.WRITE, Access.READWRITE)]
    readouts = [p for p in fields if p[2].access in (Access.READ, Access.INIT)]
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


def _readout_row(readouts: list[tuple[BaseSettings, str, Field]], controls: list[Control], ids: dict[int, str]) -> None:
    """A row of the pinned bar: each read-only field's status badge or chip, a camera's with its id (`cam_ids`)."""
    with ui.row().classes("w-full gap-3 flex-wrap items-center"):
        for settings, name, field in readouts:
            if field.widget is Widget.status:
                controls.append(build_control(settings, name, field))
            else:
                controls.append(PinnedReadout(settings, name, field, ids.get(id(settings))))


# -- the tabs ----------------------------------------------------------------------------

class TabBar:
    """The tabs of one client and their toolbar: the three toggles and expand/collapse-all act on
    the active tab, and in the middle sits the file button of the active tab when it has files of its own. The state
    remembers the active tab and each tab's toggles."""

    def __init__(self, entries: list[TabEntry], state: PanelState, files: dict[str, SettingsFile]) -> None:
        """*files* is the file of each tab with files of its own, by the tab's path."""
        self.state = state
        self.active = state.active_tab([entry.path for entry in entries])
        self.panels: dict[str, ui.tab_panel] = {}
        self.expansions: dict[str, list[Foldable]] = {}
        self.tab_of: dict[str, ui.tab] = {}
        self.buttons: dict[HideToggle, ui.button] = {}
        self.file_buttons: dict[str, ui.button] = {}

        with ui.tabs().classes("w-full poser-page rounded").props("dense outside-arrows mobile-arrows") as self.tabs:
            for entry in entries:
                tab = ui.tab(entry.path, label=generate_label(entry.path.rsplit(".", 1)[-1]))
                tab.on("click", partial(self.select, entry.path))
                self.tab_of[entry.path] = tab

        with ui.row().classes("w-full items-center"):
            for toggle in TOGGLES:
                self.buttons[toggle] = ui.button(icon=toggle.icon, on_click=partial(self.toggle, toggle)).props(
                    "dense flat size=sm"
                ).tooltip(toggle.tooltip)
            with ui.row().classes("flex-1 min-w-0 items-center no-wrap justify-center"):
                for path, file in files.items():
                    self.file_buttons[path] = file_button(file, compact=True)
            ui.button(icon="unfold_more", on_click=self.toggle_all).props("dense flat size=sm").tooltip("Expand / Collapse All")
        self.show_toggles()
        ui.add_head_html("<script>panel.keepTabScroll();</script>")   # each tab keeps its scroll position

    def panels_for(self, entries: list[TabEntry], controls: list[Control]) -> None:
        """The tab panels, one per entry, each holding its settings' body with the tab's hidden
        types applied; the active tab's panel is shown."""
        with ui.tab_panels(self.tabs, value=self.tab_of[self.active]).classes("w-full poser-tab rounded").style("padding-bottom: 320px;"):
            for name, settings in entries:
                with ui.tab_panel(self.tab_of[name]) as panel:
                    for toggle in TOGGLES:
                        if self.state.hidden(name, toggle.key, toggle.default):
                            panel.classes(add=toggle.css)
                    expansions: list[Foldable] = []
                    body(settings, controls, self.state, depth=0, expansions=expansions, path=name)
                self.panels[name] = panel
                self.expansions[name] = expansions

    def select(self, name: str) -> None:
        """A tab was clicked: remember it and show its toggles."""
        self.state.set_active_tab(name)
        self.active = name
        self.show_toggles()

    def show_toggles(self) -> None:
        """The toggle buttons as the active tab has them: grey when hiding; the active tab's file button alone."""
        for path, button in self.file_buttons.items():
            button.set_visibility(path == self.active)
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

def unbind(controls: list[Control]) -> None:
    """Unbind a gone client's controls from the mirror."""
    for control in controls:
        control.unbind()
    logger.info("Panel client closed: %d controls unbound", len(controls))
    controls.clear()


def build_page(root: BaseSettings, state: PanelState, *, title: str, port: int,
               on_exit: Callable[[], None] | None, log_buffer: LogRingBuffer | None,
               files: dict[str, SettingsFile]) -> int:
    """Build the panel page for one client inside the current NiceGUI page context.

    Returns the number of bound controls. *on_exit* is called by the exit button; *log_buffer*
    feeds the log drawer; *files* are the parts' settings files, by part."""
    controls: list[Control] = []    # the bound controls of this client
    ui.context.client.on_delete(partial(unbind, controls))     # before the build, which can fail halfway
    head(title)
    entries = tab_entries(root)
    toggle_log: list[Callable[[], None]] = []

    with ui.column().classes("poser-header w-full sticky top-0 z-50 poser-page gap-2 px-3 pb-2"):
        header(files.get(SETUP), title=title, port=port, on_exit=on_exit, toggle_log=toggle_log)
        pinned_bar(root, controls, state)
        if entries:
            tab_bar = TabBar(entries, state, {f"{SETUP}.{part}": file for part, file in files.items() if part != SETUP})
        else:
            ui.label("No settings registered.")

    # The log drawer is a fixed element at the page's top level, outside the header.
    _, toggle = build_log_drawer(log_buffer)
    toggle_log.append(toggle)

    if entries:
        tab_bar.panels_for(entries, controls)
    return len(controls)
