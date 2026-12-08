"""A bare panel page with one field of every widget, open, for the browser tests: `python -m
modules.panel.tests.widget_page <port> <state file>`. Each field's description is its name; the status light is
pinned too, and turns green half a second after the page is drawn, then red while the switch is off, its reason
"switch off". The stacks take presets, kept beside the state file."""

import sys
from enum import Enum
from pathlib import Path

from nicegui import app, ui

from modules.settings import BaseSettings, Field, Group, GroupList, Pinned, SettingsStore, Widget
from modules.utils import Color, Point2f, Rect, Verdict

from ..log_drawer import build_log_drawer
from ..page import STATIC_DIR, STATIC_URL, body, head, pinned_bar
from ..marks import Marks
from ..presets import Presets
from ..state import PanelState


class Mode(Enum):
    A = 0
    B = 1
    C = 2


class Widgets(BaseSettings):
    switch:       Field[bool]        = Field(True, description="switch")
    lamp:         Field[bool]        = Field(True, access=Field.DISPLAY, description="lamp")
    button:       Field[bool]        = Field(False, widget=Widget.button, description="button")
    why:          Field[str]         = Field("", access=Field.DISPLAY, visible=False)
    status:       Field[Verdict]     = Field(Verdict.GREY, widget=Widget.status, access=Field.DISPLAY, pinned=Pinned.MAIN, reason=why,
                                             label="Camera", description="status")
    slider:       Field[float]       = Field(0.5, min=0.0, max=1.0, step=0.01, description="slider")
    log_slider:   Field[float]       = Field(1.0, min=0.01, max=100.0, widget=Widget.log_slider, description="log_slider")
    number:       Field[float]       = Field(1.0, min=0.0, max=5.0, step=0.1, widget=Widget.number, description="number")
    number_field: Field[int]         = Field(3, widget=Widget.number_field, description="number_field")
    select:       Field[Mode]        = Field(Mode.A, description="select")
    radio:        Field[Mode]        = Field(Mode.B, widget=Widget.radio, description="radio")
    input:        Field[str]         = Field("text", description="input")
    ip_field:     Field[str]         = Field("127.0.0.1", widget=Widget.ip_field, description="ip_field")
    textarea:     Field[str]         = Field("one\ntwo", widget=Widget.textarea, description="textarea")
    color:        Field[Color]       = Field(Color(1.0, 0.5, 0.0), description="color")
    color_alpha:  Field[Color]       = Field(Color(1.0, 0.5, 0.0, 0.5), widget=Widget.color_alpha, description="color_alpha")
    point2f:      Field[Point2f]     = Field(Point2f(0.5, 0.5), description="point2f")
    rect:         Field[Rect]        = Field(Rect(0.0, 0.0, 1.0, 1.0), min=0.0, max=1.0, description="rect")
    checklist:    Field[list[Mode]]  = Field([Mode.A], widget=Widget.checklist, description="checklist")
    playlist:     Field[list[Mode]]  = Field([Mode.B], widget=Widget.playlist, description="playlist")
    order:        Field[list[Mode]]  = Field([Mode.C, Mode.A, Mode.B], widget=Widget.order, description="order")
    number_list:  Field[list[float]] = Field([1.0, 2.0], widget=Widget.number_list, description="number_list")
    switch_list:  Field[list[bool]]  = Field([True, False], widget=Widget.switch_list, description="switch_list")
    init:         Field[int]         = Field(4, access=Field.INIT, description="init")
    readout:      Field[float]       = Field(0.25, access=Field.DISPLAY, description="readout")
    playhead:     Field[list[float]] = Field([0.0, 10.0], access=Field.DISPLAY, visible=False)
    scrub:        Field[float]       = Field(-1.0, visible=False, saved=False)
    seek:         Field[float]       = Field(-1.0, visible=False, saved=False)
    timeline:     Field[list[float]] = Field([0.0, 1.0], widget=Widget.timeline, options=playhead, drag=scrub, seek=seek,
                                             saved=False, description="timeline")


class Look(BaseSettings):
    scale: Field[float] = Field(1.0, min=0.0, max=2.0, description="scale")


class Looks(BaseSettings):
    a = Group(Look)


class Stack(BaseSettings):
    enabled: Field[bool] = Field(True, description="enabled")
    layers = GroupList({Mode.A: Look, Mode.B: Looks}, default=[Mode.A, Mode.B], switch="enabled",
                       description="group_list")


class Stacks(BaseSettings):
    stack = Group(Stack)
    stack_2 = Group(Stack, defaults={"layers": []})


class Root(BaseSettings):
    widgets = Group(Widgets)
    stacks = Group(Stacks, presets=True)


class Tree:
    """The link of a page without an app: presets load into and save from *root* itself."""

    def __init__(self, store: SettingsStore, root: BaseSettings) -> None:
        self.store = store
        self.root = root

    def load(self, part: str, name: str) -> bool:
        return False

    def save(self, part: str, name: str) -> bool:
        return False

    def load_preset(self, path: str, name: str) -> bool:
        return self.store.load_preset(self.root, path, name)

    def save_preset(self, path: str, name: str) -> bool:
        self.store.save_preset(self.root, path, name)
        return True


def main() -> None:
    port, state_path = int(sys.argv[1]), Path(sys.argv[2])
    root = Root()
    root.initialize()
    state = PanelState(state_path)
    store = SettingsStore(state_path.parent / "settings")
    presets = Presets(Tree(store, root), store, root)
    for name in ("widgets", "stacks"):
        state.set_card_open(PanelState.card_key("", name), True)
    app.add_static_files(STATIC_URL, STATIC_DIR)

    @ui.page("/")
    def index() -> None:
        ui.dark_mode(True)
        ui.colors(primary="var(--poser-accent)", positive="var(--poser-success)", warning="var(--poser-attention)",
                  negative="var(--poser-danger)", dark="var(--poser-group)", dark_page="var(--poser-page)")
        head("widgets")
        with ui.column().classes("w-full max-w-3xl mx-auto px-4"):
            pinned_bar(root, [], state)
            body(root, [], state, marks=Marks(root, {}), presets=presets, depth=0, expansions=[], path="")
        _, toggle = build_log_drawer(None)
        ui.button("Log", on_click=toggle).classes("test-log-toggle")
        # the light's word comes after the page is drawn, as a camera's verdict does
        ui.timer(0.5, lambda: setattr(root.widgets, "status", Verdict.GREEN), once=True)

    # the light's word follows the switch after that: OK on, ERROR off, with its reason
    def follow(on: bool) -> None:
        root.widgets.why = "" if on else "switch off"
        root.widgets.status = Verdict.GREEN if on else Verdict.RED

    root.widgets.bind(Widgets.switch, follow)

    ui.run(port=port, show=False, reload=False, title="widgets")


if __name__ in {"__main__", "__mp_main__"}:
    main()
