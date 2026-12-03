"""The page: the panel's header, settings file controls, pinned fields, tabs and cards, built from a settings tree.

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
from modules.settings import SETUP, BaseSettings, Field, Access, Group, SettingsStore, Widget

from .controls import ActionButton, Control, Foldable, GroupBox, Layers, PinnedReadout, access_css_class, build_control, build_entry, card_row, generate_label
from .log_drawer import LOG_DRAWER_DEFAULT_HEIGHT, build_log_drawer
from .file_controls import SettingsLink, file_controls
from .state import PanelState

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_URL = "/panel"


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


# -- the settings tree -------------------------------------------------------------------

def has_visible_content(settings: BaseSettings) -> bool:
    """Whether a settings instance holds a visible field, an action or a child with one."""
    if any(f.visible for f in settings.fields.values()):
        return True
    if settings.actions:
        return True
    return any(has_visible_content(c) for c in settings.children.values())


def content_access_types(settings: BaseSettings) -> frozenset[Access]:
    """The access types of the visible fields, down the tree, with READWRITE counted as WRITE.

    A settings instance with actions counts as holding every type, so its card is never hidden.
    """
    if settings.actions:
        return frozenset({Access.WRITE, Access.READ, Access.INIT})
    types: set[Access] = set()
    for f in settings.fields.values():
        if f.visible:
            types.add(Access.WRITE if f.access in (Access.WRITE, Access.READWRITE) else f.access)
    for child in settings.children.values():
        if has_visible_content(child):
            types |= content_access_types(child)
    return frozenset(types)


# The class that hides a card when the toggles hide every access type it holds.
ACCESS_CLASS = {
    frozenset({Access.INIT}):                            "poser-only-init",
    frozenset({Access.READ}):                            "poser-only-feedback",
    frozenset({Access.WRITE}):                           "poser-only-input",
    frozenset({Access.INIT, Access.READ}):               "poser-only-init-feedback",
    frozenset({Access.INIT, Access.WRITE}):              "poser-only-init-input",
    frozenset({Access.READ, Access.WRITE}):              "poser-only-feedback-input",
    frozenset({Access.INIT, Access.READ, Access.WRITE}): "poser-only-all",
}


class TabEntry(NamedTuple):
    """One tab: its path from the root, which is its state key, and its settings."""
    path: str
    settings: BaseSettings


def tab_entries(root: BaseSettings) -> list[TabEntry]:
    """The tabs: the children of the root's children (the setup's), in order; only those with visible content."""
    return [TabEntry(f"{group}.{name}", child)
            for group, groups in root.children.items()
            for name, child in groups.children.items() if has_visible_content(child)]


# -- cards -------------------------------------------------------------------------------

def body(settings: BaseSettings, controls: list[Control], state: PanelState, *,
         depth: int, expansions: list[Foldable], path: str, layers: Layers | None = None) -> None:
    """The controls of one settings instance, in declaration order in one wrapping row, then a
    card per child with visible content but a child of layers (`Group(layers=True)`).

    A field's `block` starts a block with a full-width break and, when not empty, its label; both
    carry the field's access class, so they hide with the field. *controls* collects the bound controls, to unbind when the client is gone,
    *expansions* the cards, for the expand/collapse-all buttons; *layers* what the layer lists show
    in their rows, its own child of layers or else its card's.
    """
    for name, child in settings.children.items():
        group = getattr(type(settings), name, None)
        if isinstance(group, Group) and group.layers:
            layers = Layers(child, partial(_layer_card, state=state, depth=depth + 1, path=state.card_key(path, name)))
    with ui.row().classes("w-full gap-4 flex-wrap items-center content-start"):
        for name, field in settings.fields.items():
            if not field.visible:
                continue
            if field.block is not None:
                ui.element("div").classes(f"{access_css_class(field)} pt-2").style("flex-basis: 100%; height: 0")
                if field.block:
                    # The block's label: a fixed width, so the controls of successive blocks line up.
                    ui.label(field.block).classes(f"{access_css_class(field)} w-24 font-bold")
            control = build_entry(settings, name, field, layers)
            if control.bound:
                controls.append(control)

    for name, child in settings.children.items():
        group = getattr(type(settings), name, None)
        if has_visible_content(child) and not (isinstance(group, Group) and group.layers):
            _child_card(settings, name, child, controls, state, depth=depth, expansions=expansions, path=path,
                        layers=layers)


def _child_card(owner: BaseSettings, name: str, child: BaseSettings, controls: list[Control], state: PanelState, *,
                depth: int, expansions: list[Foldable], path: str, layers: Layers | None) -> None:
    """The group box of *owner*'s child *name*, with its group's description."""
    group = getattr(type(owner), name, None)
    description: str = group.description if isinstance(group, Group) else ""
    group_box(name, child, controls, state, depth=depth, expansions=expansions, path=path, description=description,
              layers=layers)


def group_box(name: str, settings: BaseSettings, controls: list[Control], state: PanelState, *,
              depth: int, expansions: list[Foldable], path: str, description: str = "",
              layers: Layers | None = None) -> None:
    """One settings instance as a group box (`controls.GroupBox`): its name small in the box's top line, its group's
    `description` as the name's tooltip, its body inside, greyed and locked when it is inactive. The state remembers
    whether it is open."""
    key = state.card_key(path, name)
    access_class = ACCESS_CLASS.get(content_access_types(settings), "")
    box = GroupBox(generate_label(name), open=state.card_open(key), description=description,
                   on_fold=lambda open: state.set_card_open(key, open))
    box.element.classes(("w-full" + (f" {access_class}" if access_class else "")
                         + (" poser-inactive" if settings.inactive else "")))
    expansions.append(box)
    with box.body:
        body(settings, controls, state, depth=depth + 1, expansions=expansions, path=key, layers=layers)


def _layer_card(name: str, settings: BaseSettings | None, header: Callable[[], None], controls: list[Control], *,
                state: PanelState, depth: int, path: str) -> None:
    """A layer's card, a row of a layer list: `header` builds the rest of its header; a layer without settings is
    the header alone, on the card's grey (`controls.CardBuilder`)."""
    if settings is None:
        card_row(generate_label(name), header, foldable=False).classes("w-full rounded poser-card")
        return
    card(name, settings, controls, state, depth=depth, expansions=[], path=path, header=header)


def card(name: str, settings: BaseSettings, controls: list[Control], state: PanelState, *,
         depth: int, expansions: list[Foldable], path: str, description: str = "",
         layers: Layers | None = None, header: Callable[[], None] | None = None) -> None:
    """A layer row's settings as a collapsible card: a header with its name, its group's `description` as the name's
    tooltip, what `header` builds, and, when it has children, an expand/collapse-all button; its body inside, its
    children as group boxes, greyed and locked when it is inactive. The state remembers whether it is open.
    """
    key = state.card_key(path, name)
    access_class = ACCESS_CLASS.get(content_access_types(settings), "")
    children: list[Foldable] = []
    all_open = [False]

    def toggle_children() -> None:
        all_open[0] = not all_open[0]
        if all_open[0]:
            exp.open()
            for child in children:
                child.open()
        else:
            for child in children:
                child.close()
            exp.close()

    def rest_of_header() -> None:
        if header is not None:
            header()
        if settings.children:
            button = ui.button(icon="unfold_more", on_click=toggle_children).props(
                "dense flat round size=xs"
            ).tooltip("Expand / Collapse All")
            button.on("click.stop", lambda: None)   # the click does not toggle the card itself

    exp = card_row(generate_label(name), rest_of_header, open=state.card_open(key), description=description).classes(
        "w-full rounded poser-card" + (f" {access_class}" if access_class else "")
        + (" poser-inactive" if settings.inactive else ""))
    exp.on("show", lambda: state.set_card_open(key, True))
    exp.on("hide", lambda: state.set_card_open(key, False))
    expansions.append(exp)

    with exp:
        body(settings, controls, state, depth=depth + 1, expansions=children, path=key, layers=layers)
    expansions.extend(children)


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
    """The page's stylesheet and script, the overlay the script shows while the server is gone, and
    the Shift step of the number boxes."""
    ui.add_head_html(
        f'<link rel="stylesheet" href="{STATIC_URL}/panel.css">'
        f'<script src="{STATIC_URL}/panel.js"></script>'
        f"<script>panel.installShutdownOverlay({_js(title)}, {_js(LOG_DRAWER_DEFAULT_HEIGHT)});"
        "panel.installShiftStep();</script>"
    )


def _js(value: str) -> str:
    """*value* as a JavaScript string literal that cannot close a script element."""
    return json.dumps(value).replace("</", "<\\/")


def header(link: SettingsLink, store: SettingsStore, *, title: str, port: int, on_exit: Callable[[], None] | None,
           toggle_log: list[Callable[[], None]]) -> None:
    """The title, the log and connection buttons, the setup's file controls and the exit button.

    *toggle_log* is filled by the caller once the log drawer exists, since the drawer is built
    outside the header.
    """
    with ui.row().classes("w-full items-center flex-wrap gap-1"):
        if title:
            ui.label(title).classes("text-2xl font-bold")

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

        with ui.row().classes("flex-1 items-center gap-1 flex-nowrap justify-center"):
            file_controls(link, store, SETUP)

        if on_exit:
            async def do_exit() -> None:
                await ui.run_javascript("showShutdownScreen()")
                on_exit()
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
            with ui.row().classes("w-full gap-4 flex-wrap items-end"):
                for settings, name, field in inputs:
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
    the active tab, and in the middle sit the file controls of the active tab when it has files of its own. The state
    remembers the active tab and each tab's toggles."""

    def __init__(self, entries: list[TabEntry], state: PanelState, link: SettingsLink, store: SettingsStore,
                 files: dict[str, str]) -> None:
        """*files* is each tab with files of its own, by its path: its part's name."""
        self.state = state
        self.active = state.active_tab([entry.path for entry in entries])
        self.panels: dict[str, ui.tab_panel] = {}
        self.expansions: dict[str, list[Foldable]] = {}
        self.all_open: dict[str, bool] = {}
        self.tab_of: dict[str, ui.tab] = {}
        self.buttons: dict[HideToggle, ui.button] = {}
        self.file_rows: dict[str, ui.row] = {}

        with ui.tabs().classes("w-full poser-page rounded").props("dense") as self.tabs:
            for entry in entries:
                tab = ui.tab(entry.path, label=generate_label(entry.path.rsplit(".", 1)[-1]))
                tab.on("click", partial(self.select, entry.path))
                self.tab_of[entry.path] = tab

        with ui.row().classes("w-full items-center"):
            for toggle in TOGGLES:
                self.buttons[toggle] = ui.button(icon=toggle.icon, on_click=partial(self.toggle, toggle)).props(
                    "dense flat size=sm"
                ).tooltip(toggle.tooltip)
            ui.element("div").classes("flex-1")
            for path, part in files.items():
                with ui.row().classes("items-center gap-1 flex-nowrap") as row:
                    file_controls(link, store, part, compact=True)
                self.file_rows[path] = row
            ui.element("div").classes("flex-1")
            ui.button(icon="unfold_more", on_click=self.toggle_all).props("dense flat size=sm").tooltip("Expand / Collapse All")
        self.show_toggles()
        ui.add_head_html("<script>panel.keepTabScroll();</script>")   # each tab keeps its scroll position

    def panels_for(self, entries: list[TabEntry], controls: list[Control]) -> None:
        """The tab panels, one per entry, each holding its settings' body with the tab's hidden
        types applied; the active tab's panel is shown."""
        with ui.tab_panels(self.tabs, value=self.tab_of[self.active]).classes("w-full poser-card rounded").style("padding-bottom: 320px;"):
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
        """The toggle buttons as the active tab has them: grey when hiding; the active tab's file controls alone."""
        for path, row in self.file_rows.items():
            row.set_visibility(path == self.active)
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
        """Open every card of the active tab, or close them all the next time."""
        expansions = self.expansions.get(self.active)
        if not expansions:
            return
        self.all_open[self.active] = not self.all_open.get(self.active, False)
        for exp in expansions:
            if self.all_open[self.active]:
                exp.open()
            else:
                exp.close()


# -- the page ----------------------------------------------------------------------------

def unbind(controls: list[Control]) -> None:
    """Unbind a gone client's controls from the mirror."""
    for control in controls:
        control.unbind()
    logger.info("Panel client closed: %d controls unbound", len(controls))
    controls.clear()


def build_page(root: BaseSettings, state: PanelState, *, title: str, port: int,
               on_exit: Callable[[], None] | None, log_buffer: LogRingBuffer | None,
               link: SettingsLink, store: SettingsStore) -> int:
    """Build the panel page for one client inside the current NiceGUI page context.

    Returns the number of bound controls. *on_exit* is called by the exit button; *log_buffer*
    feeds the log drawer; *link* loads and saves the settings files on the app, *store* lists them."""
    controls: list[Control] = []    # the bound controls of this client
    ui.context.client.on_delete(partial(unbind, controls))     # before the build, which can fail halfway
    head(title)
    entries = tab_entries(root)
    toggle_log: list[Callable[[], None]] = []

    with ui.column().classes("w-full sticky top-0 z-50 poser-page gap-2 px-3 pt-3 pb-2"):
        header(link, store, title=title, port=port, on_exit=on_exit, toggle_log=toggle_log)
        pinned_bar(root, controls, state)
        if entries:
            files = {f"{SETUP}.{tab}": tab for tab in SettingsStore.tabs(root)}
            tab_bar = TabBar(entries, state, link, store, files)
        else:
            ui.label("No settings registered.")

    # The log drawer is a fixed element at the page's top level, outside the header.
    _, toggle = build_log_drawer(log_buffer)
    toggle_log.append(toggle)

    if entries:
        tab_bar.panels_for(entries, controls)
    return len(controls)
