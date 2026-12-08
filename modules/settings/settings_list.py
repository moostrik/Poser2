"""SettingsList, an ordered list of child settings instances, each of a kind, made by a `GroupList` (SETTINGS.md,
Group lists)."""

from __future__ import annotations

import logging
import secrets
import threading
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any, Collection, Generic, Mapping, Sequence, TypeVar, cast

from modules.utils import Broadcast

from .base_settings import BaseSettings
from .group_list import Kind

logger = logging.getLogger(__name__)

K = TypeVar("K", bound=Enum)


def new_id() -> str:
    """A child's id: short, without a dot, and unique in practice, so the app and the panel, each in its own process,
    can both make one."""
    return secrets.token_hex(4)


class ListOp(IntEnum):
    """What a change did to a list's children."""
    ADD = 0
    REMOVE = 1
    MOVE = 2
    REPLACE = 3
    ENABLE = 4


@dataclass(frozen=True)
class ListChange:
    """A change of a list's children: an add (child *id*, now at *index*), a remove (*id*), a move (*id*, now at
    *index*), a replace (every child) or an enable (*id* turned on or off)."""
    op: ListOp
    id: str = ""
    index: int = 0


class SettingsList(BaseSettings, Generic[K]):
    """An ordered list of child settings instances, each of a kind of `kinds`, by their ids: a path goes through it as
    through a group (`<list>.<id>.<field>`), and a file holds it as a list of ``{id, kind, enabled, ...}``, its
    order. Beside its kind a child is on or off (`is_enabled`): off, it keeps its settings and is not used. `add`,
    `insert`, `remove`, `move`, `replace` and `set_enabled` change it, each under its lock, and tell `on_change` after. A reader on
    another thread takes `items()` or `children`, copies made under the lock. A new child takes its kind's starting
    values, the list's inactive mark and, once the list is initialized, its lock on `INIT` fields."""

    def __init__(self, kinds: Mapping[K, Kind]) -> None:
        super().__init__()
        object.__setattr__(self, "kinds", dict(kinds))
        object.__setattr__(self, "_kinds_of", {})       # id → kind
        object.__setattr__(self, "_off", set())         # the ids of the children that are off
        object.__setattr__(self, "_list_lock", threading.RLock())
        object.__setattr__(self, "on_change", Broadcast(name="settings list"))

    _form = list
    kinds: dict[K, Kind]
    on_change: Broadcast[[ListChange]]
    _kinds_of: dict[str, K]
    _off: set[str]
    _list_lock: threading.RLock

    @property
    def kind_type(self) -> type[K]:
        """The enum of the kinds."""
        return type(next(iter(self.kinds)))

    def kind(self, value: Any) -> K:
        """The kind *value* is, or names; raises KeyError for none of `kinds`."""
        kind = self.kind_type[value] if isinstance(value, str) else value
        if kind not in self.kinds:
            raise KeyError(f"No kind {value!r} in this list")
        return cast(K, kind)

    # -- reading -------------------------------------------------------------------

    @property
    def children(self) -> dict[str, BaseSettings]:
        with self._list_lock:
            return dict(self._children)

    def items(self) -> list[tuple[str, K, BaseSettings]]:
        """Each child's id, kind and settings, in order."""
        with self._list_lock:
            return [(id_, self._kinds_of[id_], child) for id_, child in self._children.items()]

    def ids(self) -> list[str]:
        with self._list_lock:
            return list(self._children)

    def kind_of(self, id_: str) -> K:
        with self._list_lock:
            return self._kinds_of[id_]

    def is_enabled(self, id_: str) -> bool:
        """Whether child *id_* is on."""
        with self._list_lock:
            return id_ not in self._off

    def index(self, id_: str) -> int:
        with self._list_lock:
            return list(self._children).index(id_)

    # -- changing ------------------------------------------------------------------

    def make_child(self, kind: Any) -> BaseSettings:
        """A new child of *kind*, at its kind's starting values, inactive when the list is and locked like it."""
        spec: Kind = self.kinds[self.kind(kind)]
        child: BaseSettings = spec.settings_type(**{n: v for n, v in spec.defaults.items() if "." not in n})
        for path, value in spec.defaults.items():
            if "." in path:
                *parts, name = path.split(".")
                part = child
                for part_name in parts:
                    part = part._children[part_name]
                part._fields[name]._apply(part, value, from_parent=True)
        if self.inactive:
            child.set_inactive()
        if self._initialized:
            child.initialize()
        return child

    def add(self, kind: Any, index: int | None = None, id_: str | None = None) -> str:
        """A new child of *kind* at *index* (the end when None or past it); its id, *id_* or a new one."""
        return self.insert(id_ if id_ is not None else new_id(), kind, self.make_child(kind), index)

    def insert(self, id_: str, kind: Any, child: BaseSettings, index: int | None = None, enabled: bool = True) -> str:
        """*child*, of *kind*, with id *id_*, at *index* (the end when None or past it), on or off: a child moved from
        another list keeps its id, its values and whether it is on. Raises KeyError when the list holds the id
        already."""
        kind = self.kind(kind)
        with self._list_lock:
            if id_ in self._children:
                raise KeyError(f"The list holds a child '{id_}' already")
            order: list[tuple[str, BaseSettings]] = list(self._children.items())
            at: int = len(order) if index is None else min(max(index, 0), len(order))
            order.insert(at, (id_, child))
            self._set_order(order)
            self._kinds_of[id_] = kind
            if not enabled:
                self._off.add(id_)
        self.on_change(ListChange(ListOp.ADD, id_, at))
        return id_

    def remove(self, id_: str) -> BaseSettings:
        """Take child *id_* out; it is returned, to go elsewhere or be dropped."""
        with self._list_lock:
            child: BaseSettings = self._children[id_]
            self._set_order([(i, c) for i, c in self._children.items() if i != id_])
            del self._kinds_of[id_]
            self._off.discard(id_)
        self.on_change(ListChange(ListOp.REMOVE, id_))
        return child

    def move(self, id_: str, index: int) -> None:
        """Child *id_* to *index* (the end when past it)."""
        with self._list_lock:
            order: list[tuple[str, BaseSettings]] = [(i, c) for i, c in self._children.items() if i != id_]
            at: int = min(max(index, 0), len(order))
            order.insert(at, (id_, self._children[id_]))
            self._set_order(order)
        self.on_change(ListChange(ListOp.MOVE, id_, at))

    def set_enabled(self, id_: str, enabled: bool) -> None:
        """Child *id_* on or off; raises KeyError for no such child."""
        with self._list_lock:
            if id_ not in self._children:
                raise KeyError(f"No child '{id_}' in this list")
            if enabled == (id_ not in self._off):
                return
            self._off.discard(id_) if enabled else self._off.add(id_)
        self.on_change(ListChange(ListOp.ENABLE, id_))

    def replace(self, children: Sequence[tuple[str, Any]] | Sequence[tuple[str, Any, BaseSettings]],
                off: Collection[str] = ()) -> None:
        """Every child at once: each (id, kind) a new child at its kind's starting values, or (id, kind, settings);
        the ids in *off* are off, the others on."""
        order: list[tuple[str, BaseSettings]] = []
        kinds: dict[str, K] = {}
        for entry in children:
            id_, kind = entry[0], self.kind(entry[1])
            child: BaseSettings = entry[2] if len(entry) > 2 else self.make_child(kind)    # pyright: ignore[reportGeneralTypeIssues]
            order.append((id_, child))
            kinds[id_] = kind
        with self._list_lock:
            self._set_order(order)
            object.__setattr__(self, "_kinds_of", kinds)
            object.__setattr__(self, "_off", {id_ for id_ in off if id_ in kinds})
        self.on_change(ListChange(ListOp.REPLACE))

    def _set_order(self, order: list[tuple[str, BaseSettings]]) -> None:
        object.__setattr__(self, "_children", dict(order))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SettingsList):
            return NotImplemented
        return self.items() == other.items() and self._off == other._off

    __hash__: None = None  # mutable — unhashable

    # -- files -----------------------------------------------------------------------

    def _to_dict(self, inside: set[int]) -> Any:
        with self._list_lock:
            off: set[str] = set(self._off)
        return [{"id": id_, "kind": kind.name, "enabled": id_ not in off, **child._to_dict(inside)}
                for id_, kind, child in self.items()]

    def update_from_dict(self, data: Any) -> None:
        """Every child from *data*, a list of ``{id, kind, enabled, ...}``: a child without an id gets one, one without
        `enabled` is on, and one of a kind the list does not have is logged and skipped. A load replaces the
        children."""
        children: list[tuple[str, Any, BaseSettings]] = []
        seen: set[str] = set()
        off: set[str] = set()
        for raw in data:
            if not isinstance(raw, dict) or "kind" not in raw:
                logger.warning("SettingsList.update_from_dict: skipping %r — no kind", raw)
                continue
            try:
                kind = self.kind(raw["kind"])
            except KeyError:
                logger.warning("SettingsList.update_from_dict: skipping unknown kind %r", raw["kind"])
                continue
            id_ = raw.get("id")
            if not isinstance(id_, str) or not id_ or "." in id_ or id_ in seen:
                id_ = new_id()
            seen.add(id_)
            child: BaseSettings = self.make_child(kind)
            child.update_from_dict({k: v for k, v in raw.items() if k not in ("id", "kind", "enabled")})
            children.append((id_, kind, child))
            if raw.get("enabled", True) is False:
                off.add(id_)
        self.replace(children, off)
