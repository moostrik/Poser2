"""The panel process: NiceGUI serving the page of a settings mirror, linked to the app that holds the tree.

``PanelServer`` starts it as a new Python running ``main()``. It reads the link's key from stdin,
listens on a free localhost port, prints the port and takes the app's one connection. What the page writes
changes the mirror, and the mirror sends it on; what the app sends is set on the mirror on NiceGUI's loop.
It ends with the connection: on the app's ``stop``, or when the app is gone.
"""

import logging
import os
import sys
import threading
import time
from functools import partial
from multiprocessing.connection import Connection, Listener
from typing import Any, Callable

from nicegui import Client, app as nicegui_app, core, ui

from modules.utils import Broadcast, LogEntry, LogRingBuffer
from modules.settings import Access, BaseSettings, Field, ListChange, ListOp, SettingsList, SettingsStore, Widget, mirror

from .app_window import APP_QUERY, SELF_CLOSE_SCRIPT, open_app_window
from .address_button import local_ips
from .page import STATIC_DIR, STATIC_URL, build_page
from .presets import Presets
from .settings_file import SettingsFile
from .state import STATE_FILE, PanelState

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
CONNECT_TIMEOUT = 15.0  # seconds the process waits for the app's connection before it ends
REPLY_TIMEOUT = 5.0     # seconds a settings file's load or save waits for the app's answer
FILE_CHECK_INTERVAL = 0.25  # seconds between the comparisons of a written mirror with the loaded files


class AppLink:
    """The panel's end of the link: sends what the mirror is written, sets on it what the app sends. A group list's
    add, remove, move and enable go as they happen, in the pipe of the values, so they keep their order; an add
    carries the child's values and whether it is on. What the app sends replaces a list's children whole (`mirror.apply_shapes`).

    It is the page's `SettingsLink` too: a load or save of a file or a preset waits for the app's answer, on the loop that
    called it, which the receiver thread does not need. *on_loop* runs a call on the page's loop from
    the receiver thread; *on_end* is called when the app stops the link or is gone."""

    def __init__(self, conn: Connection, log_buffer: LogRingBuffer, *,
                 on_loop: Callable[..., Any], on_end: Callable[[], Any]) -> None:
        self.conn = conn
        self.log_buffer = log_buffer
        self.on_loop = on_loop
        self.on_end = on_end
        self._send_lock = threading.RLock()
        self._from_app = False      # set while the app's values are applied: those are not sent back
        self._bound: list[tuple[str, BaseSettings, Field, Callable[[Any], None]]] = []     # path first
        self._lists: list[tuple[str, SettingsList, Callable[[ListChange], None]]] = []
        self._replies: dict[int, tuple[threading.Event, list[bool]]] = {}
        self._request_lock = threading.Lock()
        self._next_request = 0
        self.root: BaseSettings | None = None
        self.on_write: Broadcast[[]] = Broadcast(name="mirror write")    # after a write to the mirror, either way

    # -- the mirror ---------------------------------------------------------------

    def watch(self, root: BaseSettings) -> None:
        """Send every write to *root*'s fields, every press of its buttons and every change of its group lists."""
        self.root = root
        self._bind(root, "")

    def close(self) -> None:
        self._unbind("")

    def _bind(self, top: BaseSettings, top_path: str) -> None:
        """Bind the fields and lists of *top*, at *top_path*, and of its children."""
        for path, settings in mirror.walk(top, top_path):
            if isinstance(settings, SettingsList):
                on_list: Callable[[ListChange], None] = partial(self._list_changed, path, settings)
                settings.on_change.add_callback(on_list)
                self._lists.append((path, settings, on_list))
            for name, field in settings.fields.items():
                if field.widget is Widget.button:
                    callback: Callable[[Any], None] = partial(self._fired, path, name)
                else:
                    callback = partial(self._written, path, name, field)
                settings.bind(field, callback)
                self._bound.append((path, settings, field, callback))

    def _unbind(self, top_path: str, below: bool = False) -> None:
        """Unbind what `_bind` bound at *top_path* and under it, or with *below* only under it; the root's "" is
        everything."""
        def under(path: str) -> bool:
            return not top_path or (path == top_path and not below) or path.startswith(f"{top_path}.")
        for path, settings, field, callback in self._bound:
            if under(path):
                settings.unbind(field, callback)
        for path, settings_list, on_list in self._lists:
            if under(path):
                settings_list.on_change.remove_callback(on_list)
        self._bound = [entry for entry in self._bound if not under(entry[0])]
        self._lists = [entry for entry in self._lists if not under(entry[0])]

    def _list_changed(self, path: str, settings_list: SettingsList, change: ListChange) -> None:
        """A change of the list at *path*: its children's binds follow, and the page's goes to the app."""
        child_path: str = f"{path}.{change.id}"
        if change.op is ListOp.ADD:
            self._bind(settings_list.children[change.id], child_path)
        elif change.op is ListOp.REMOVE:
            self._unbind(child_path)
        elif change.op is ListOp.REPLACE:
            self._unbind(path, below=True)
            for child_id, child in settings_list.children.items():
                self._bind(child, f"{path}.{child_id}")
        if self._from_app:
            return
        if change.op is ListOp.ADD:
            child: BaseSettings = settings_list.children[change.id]
            self.send(("add", path, change.index, change.id, settings_list.kind_of(change.id).name,
                       mirror.values(child, child_path), settings_list.is_enabled(change.id)))
        elif change.op is ListOp.REMOVE:
            self.send(("remove", path, change.id))
        elif change.op is ListOp.MOVE:
            self.send(("move", path, change.id, change.index))
        elif change.op is ListOp.ENABLE:
            self.send(("enable", path, change.id, settings_list.is_enabled(change.id)))
        else:
            logger.warning("A replace of list '%s' is the app's alone; not sent", path)
            return
        self.on_write()

    def _written(self, path: str, name: str, field: Field, value: Any) -> None:
        if not self._from_app:
            self.send(("set", path, name, mirror.encode_value(field, value)))
            self.on_write()

    def _fired(self, path: str, name: str, _value: Any) -> None:
        self.send(("fire", path, name))

    def _apply(self, values: mirror.Values) -> None:
        """The app's values, on NiceGUI's loop, where the page reads the mirror."""
        assert self.root is not None
        self._from_app = True
        try:
            mirror.apply(self.root, values)
        finally:
            self._from_app = False
        if any(self._saved(path, names) for path, names in values.items()):
            self.on_write()

    def _apply_shapes(self, shapes: mirror.Shapes) -> None:
        """The app's group lists, on NiceGUI's loop, before the values that follow them."""
        assert self.root is not None
        self._from_app = True
        try:
            mirror.apply_shapes(self.root, shapes)
        finally:
            self._from_app = False
        self.on_write()

    def _saved(self, path: str, names: dict[str, Any]) -> bool:
        """Whether any of the fields *names* at *path* can be in a settings file: a `DISPLAY` field cannot."""
        assert self.root is not None
        try:
            fields = mirror.find(self.root, path).fields
        except KeyError:
            return False
        return any(name in fields and fields[name].access is not Access.DISPLAY for name in names)

    # -- the page's requests ------------------------------------------------------

    def load(self, part: str, name: str) -> bool:
        return self._request("load", part, name)

    def save(self, part: str, name: str) -> bool:
        return self._request("save", part, name)

    def load_preset(self, path: str, name: str) -> bool:
        return self._request("load_preset", path, name)

    def save_preset(self, path: str, name: str) -> bool:
        return self._request("save_preset", path, name)

    def exit(self) -> None:
        self.send(("exit",))

    def _request(self, kind: str, target: str, name: str) -> bool:
        """Ask the app to *kind* (load or save a file or a preset) *name* of *target*, a part or a group path; its
        answer, False when none comes."""
        with self._request_lock:
            self._next_request += 1
            request = self._next_request
        event, answer = threading.Event(), [False]
        self._replies[request] = (event, answer)
        self.send((kind, request, target, name))
        if not event.wait(REPLY_TIMEOUT):
            logger.warning("%s of %s '%s': no answer from the app in %.0f s", kind, target, name, REPLY_TIMEOUT)
        self._replies.pop(request, None)
        return answer[0]

    # -- the connection -----------------------------------------------------------

    def send(self, message: tuple) -> None:
        with self._send_lock:
            try:
                self.conn.send(message)
            except (OSError, ValueError):
                pass    # the app is gone; the receiver thread ends the process

    def receive(self) -> None:
        """The receiver thread: hand on what the app sends until it stops or is gone, then shut down."""
        while True:
            try:
                message = self.conn.recv()
            except (EOFError, OSError):
                break
            kind = message[0]
            if kind == "values":
                self.on_loop(self._apply, message[1])
            elif kind == "lists":
                self.on_loop(self._apply_shapes, message[1])
            elif kind == "log":
                for entry in message[1]:
                    self.log_buffer.add(LogEntry(*entry))
            elif kind == "reply":
                reply = self._replies.get(message[1])
                if reply is not None:
                    reply[1][0] = message[2]
                    reply[0].set()
            elif kind == "stop":
                break
            else:
                logger.warning("Unknown message %r from the app", kind)
        self.on_end()


class LinkHandler(logging.Handler):
    """Sends the process's log records to the app, which logs them as its own: one log, the drawer's too."""

    def __init__(self, link: AppLink) -> None:
        super().__init__()
        self.link = link

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.link.send(("log", {
                "name": record.name, "levelno": record.levelno, "levelname": record.levelname,
                "msg": LogRingBuffer.format_message(record), "created": record.created, "msecs": record.msecs,
                "threadName": f"panel {record.threadName}",
            }))
        except Exception:
            self.handleError(record)


def _connect() -> Connection:
    """The app's connection: the key from stdin, the port on stdout."""
    authkey = bytes.fromhex(sys.stdin.readline().strip())
    listener = Listener((HOST, 0), authkey=authkey)
    port = listener.address[1]
    assert isinstance(port, int)                            # a socket's address: (host, port)
    print(port, flush=True)
    if sys.stderr is not None:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())   # stdout's pipe carries the port alone
    watchdog = threading.Timer(CONNECT_TIMEOUT, os._exit, (1,))
    watchdog.daemon = True
    watchdog.start()
    conn = listener.accept()
    assert isinstance(conn, Connection)                     # a socket's, never a pipe's
    watchdog.cancel()
    listener.close()
    return conn


def main() -> None:
    conn = _connect()
    _, description, values, config, entries = conn.recv()

    log_buffer = LogRingBuffer()
    for entry in entries:
        log_buffer.add(LogEntry(*entry))
    def on_loop(call: Callable[..., Any], *args: Any) -> None:
        assert core.loop is not None    # the receiver thread starts with NiceGUI's loop
        core.loop.call_soon_threadsafe(call, *args)

    link = AppLink(conn, log_buffer, on_loop=on_loop, on_end=nicegui_app.shutdown)
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(LinkHandler(link))
    root_logger.setLevel(config["log_level"])

    root = mirror.build_mirror(description)
    mirror.apply(root, values)
    link.watch(root)

    store = SettingsStore(config["folder"], config["fallback_name"])
    files: dict[str, SettingsFile] = {part: SettingsFile(link, store, root, part) for part in SettingsStore.parts(root)}
    for file in files.values():
        link.on_write.add_callback(file.touch)
    presets = Presets(link, store, root)
    state = PanelState(store.folder / STATE_FILE)
    state.load()
    name: str = config["name"]
    port: int = config["port"]

    # The page's stylesheet and script; a short cache age, so an edit shows at the next reload.
    nicegui_app.add_static_files(STATIC_URL, STATIC_DIR, max_cache_age=10)

    @ui.page("/")
    def index(client: Client):
        started = time.perf_counter()
        if APP_QUERY in client.request.query_params:
            ui.add_body_html(f"<script>{SELF_CLOSE_SCRIPT}</script>")
        ui.dark_mode(True)   # the panel is dark; the client's preference is not asked
        # Quasar's brand colors from the palette (panel.css): one strength per name, no other hue
        ui.colors(primary="var(--poser-accent)", secondary="var(--poser-accent)", accent="var(--poser-accent)",
                  info="var(--poser-accent)", positive="var(--poser-success)", warning="var(--poser-attention)",
                  negative="var(--poser-danger)", dark="var(--poser-group)", dark_page="var(--poser-page)")
        ui.add_head_html('<style>* { transition-duration: 0s !important; animation-duration: 0s !important; }</style>')
        with ui.column().classes("w-full max-w-3xl mx-auto px-4 pb-4"):     # no top padding: the header starts at the top
            controls = build_page(root, state, name=name, port=port, on_exit=link.exit, log_buffer=log_buffer,
                                  files=files, presets=presets)
        # The page is built on the event loop, which holds the app's values and every other client's
        # commit meanwhile: the number says whether the build must get cheaper.
        logger.info("Panel built in %.0f ms, %d bound controls", (time.perf_counter() - started) * 1000, controls)

    nicegui_app.on_startup(lambda: threading.Thread(target=link.receive, daemon=True, name="receive").start())

    def check_files() -> None:
        for file in files.values():
            file.check()

    nicegui_app.timer(FILE_CHECK_INTERVAL, check_files)

    if config["browser"]:
        threading.Thread(
            target=open_app_window, args=(port,),
            kwargs=dict(x=config["browser_x"], y=config["browser_y"],
                        width=config["browser_width"], height=config["browser_height"]),
            daemon=True, name="window",
        ).start()
    for ip in local_ips():
        logger.info("Panel: http://%s:%s", ip, port)
    logger.info("Panel: http://localhost:%s", port)

    ui.run(
        port=port,
        title=name,
        reload=False,
        show=False,
        dark=True,
        viewport="width=device-width, initial-scale=1, viewport-fit=cover",   # the page reaches under a phone's notch
        show_welcome_message=False,
        uvicorn_logging_level="warning",
        log_config=None,
    )
    link.close()
    conn.close()
    os._exit(0)     # NiceGUI's threads do not hold the process open
