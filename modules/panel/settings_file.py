"""A part's settings file as the panel holds it: which file is loaded, and whether the values still match it."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Protocol

from modules.settings import SETUP, Access, BaseSettings, SettingsStore, mirror
from modules.utils import Broadcast

logger = logging.getLogger(__name__)


class SettingsLink(Protocol):
    """Where a part's file is loaded into and saved from: the app's settings tree, in the app's process.
    The files themselves (the list, the default star, a delete) are the panel's `SettingsStore`."""

    def load(self, part: str, name: str) -> bool: ...

    def save(self, part: str, name: str) -> bool: ...


Ask = Callable[[Callable[[], Any]], None]
"""Asks the user to confirm, and calls what it is given on a yes."""


class SettingsFile:
    """Part *part*'s loaded file, shared by every client: its name (None when none is), and whether the values
    differ from it, `changed`. The panel compares its own mirror of the tree (*root*) with the file, so the app does
    nothing for it; it compares only what a file is saved with (`BaseSettings.to_dict`), and `INIT` fields are left
    out, as a load cannot change them, and so are values the mirror only shows as text. `touch` says the mirror was written; `check` then compares again, and tells `on_change` when the name or
    `changed` differ from what it last told."""

    def __init__(self, link: SettingsLink, store: SettingsStore, root: BaseSettings, part: str) -> None:
        self.link = link
        self.store = store
        self.root = root
        self.part = part
        self.on_change: Broadcast[[]] = Broadcast(name=f"{part} file")
        default: str = store.default(part)
        self.name: str | None = default if store.path(part, default).exists() else None
        self._data: dict[str, Any] | None = None
        self._read()
        self.changed: bool = self._compare()
        self._stale = False

    # -- the comparison ------------------------------------------------------------

    def touch(self) -> None:
        """The mirror was written: `check` compares again."""
        self._stale = True

    def check(self) -> None:
        """Compare the mirror with the file when it was written since the last check; tell a change."""
        if not self._stale:
            return
        self._stale = False
        self._set(self.name, self._compare())

    def _read(self) -> None:
        """The loaded file's values, kept until the next load or save; None when it is unreadable."""
        self._data = None
        if self.name is None:
            return
        try:
            data: Any = json.loads(self.store.path(self.part, self.name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Settings file %s '%s' unreadable", self.part, self.name)
            return
        self._data = data if isinstance(data, dict) else None

    def _settings(self) -> BaseSettings:
        """The part's settings in the mirror: the root for the setup, else its tab."""
        return self.root if self.part == SETUP else self.root.children[SETUP].children[self.part]

    def _compare(self) -> bool:
        """Whether the mirror's values differ from the file's; without a file they do."""
        if self._data is None:
            return True
        return _differs(self._settings(), self._data)

    def _set(self, name: str | None, changed: bool) -> None:
        if (name, changed) == (self.name, self.changed):
            return
        self.name, self.changed = name, changed
        self.on_change()

    # -- the menu's actions --------------------------------------------------------

    def names(self) -> list[str]:
        """The part's files, sorted."""
        return self.store.scan(self.part)

    def default(self) -> str:
        """The name of the part's default file."""
        return self.store.default(self.part)

    def pick(self, name: str, ask: Ask, done: Callable[[bool], None]) -> None:
        """Load file *name* and tell *done* whether it worked, after *ask*'s yes when the values differ from the loaded
        file; the loaded file itself is no pick."""
        if name != self.name:
            self._discard_then(lambda: done(self.load(name)), ask)

    def revert(self, ask: Ask, done: Callable[[bool], None]) -> None:
        """Load the loaded file again and tell *done* whether it worked, after *ask*'s yes when the values differ from
        it."""
        name = self.name
        if name is None:
            done(False)
            return
        self._discard_then(lambda: done(self.load(name)), ask)

    def _discard_then(self, load: Callable[[], None], ask: Ask) -> None:
        """*load*, after *ask*'s yes when the values differ from the loaded file: a load discards them."""
        if self.changed:
            ask(load)
        else:
            load()

    def load(self, name: str) -> bool:
        """Load file *name* into the app; whether it worked. The values arrive with the next link tick, and the
        comparison follows them."""
        if not self.link.load(self.part, name):
            return False
        self._loaded(name)
        return True

    def save(self) -> bool:
        """Write the app's values to the loaded file; whether it worked."""
        return self.name is not None and self.save_as(self.name)

    def save_as(self, name: str, default: bool = False) -> bool:
        """Write the app's values to file *name*, which is then the loaded one and, with *default*, the default file;
        whether it worked. Raises ``ValueError`` for a name the store refuses."""
        self.store.validate_name(name)
        if not self.link.save(self.part, name):
            return False
        if default:
            self.store.set_default(self.part, name)
        self._loaded(name)
        return True

    def set_default(self) -> None:
        """Make the loaded file the part's default file."""
        if self.name is not None:
            self.store.set_default(self.part, self.name)
            self.on_change()

    def delete(self, name: str) -> None:
        """Delete file *name*; no file is loaded then when it was the loaded one. Raises ``ValueError`` for the default
        file, so a part always has its default file."""
        if name == self.default():
            raise ValueError(f"{self.part} '{name}' is the default file")
        self.store.delete(self.part, name)
        if name == self.name:
            self._loaded(None)

    def _loaded(self, name: str | None) -> None:
        self.name = name
        self._read()
        self.changed = self._compare()
        self.on_change()


def _differs(settings: BaseSettings, data: dict[str, Any]) -> bool:
    """Whether any value *data* holds differs from *settings*'; what it does not hold, or a file is not saved with
    (an older file's `DISPLAY` or unsaved field), is not compared."""
    for key, raw in data.items():
        child: BaseSettings | None = settings.children.get(key)
        if child is not None:
            if isinstance(raw, dict) and _differs(child, raw):
                return True
            continue
        field = settings.fields.get(key)
        if field is None or field.access in (Access.INIT, Access.DISPLAY) or not field.saved or field.type_ is mirror.Shown:
            continue
        if field.to_json_value(settings) != raw:
            return True
    return False
