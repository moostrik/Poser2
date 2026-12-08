"""GroupList, the descriptor that declares an ordered list of child settings instances on a parent, each of a kind
(SETTINGS.md, Group lists)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, Mapping, Sequence, TypeVar, overload

if TYPE_CHECKING:
    from .base_settings import BaseSettings
    from .settings_list import SettingsList

K = TypeVar("K", bound=Enum)


@dataclass(frozen=True)
class Kind:
    """What a child of one kind is: its settings class, and the starting values of its fields in place of the class
    defaults, a part inside it by a dotted path, as `Group(defaults=...)` gives them to one child."""
    settings_type: type
    defaults: Mapping[str, Any] = field(default_factory=dict)


class GroupList(Generic[K]):
    """The descriptor that declares an ordered list of child settings instances on a parent (`SettingsList`), each of
    a kind of *kinds*: the kind's settings class, or its class and its starting values (`Kind`). A new list holds
    children of the kinds *default*, or of those a parent's `Group(defaults=...)` names for it. *description* is one
    short line of panel text. *switch* names a bool field of the parent that switches on or off what the list shows;
    the panel shows it at the list's title. A GUI hint."""

    def __init__(self, kinds: Mapping[K, type | Kind], *, default: Sequence[K] = (), description: str = "",
                 switch: str | None = None) -> None:
        self.kinds: dict[K, Kind] = {kind: value if isinstance(value, Kind) else Kind(value)
                                     for kind, value in kinds.items()}
        if not self.kinds:
            raise TypeError("A GroupList needs at least one kind")
        self.default: list[K] = list(default)
        self.description: str = description
        self.switch: str | None = switch
        self.name: str = ""

    @property
    def kind_type(self) -> type[K]:
        """The enum of the kinds."""
        return type(next(iter(self.kinds)))

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    @overload
    def __get__(self, obj: None, objtype: type) -> GroupList[K]: ...
    @overload
    def __get__(self, obj: BaseSettings, objtype: type) -> SettingsList[K]: ...

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        if obj is None:
            return self
        return obj._children[self.name]

    def __set__(self, obj: BaseSettings, value: Any) -> None:
        raise AttributeError(f"Cannot replace group list '{self.name}' — add, remove or move its children instead")

    def make(self, kinds: Sequence[Any] | None = None) -> SettingsList[K]:
        """A new list holding a child of each of *kinds* (a kind or its name), or of `default`."""
        from .settings_list import SettingsList, new_id     # SettingsList is a BaseSettings, which imports this
        settings_list: SettingsList[K] = SettingsList(self.kinds)
        settings_list.replace([(new_id(), kind) for kind in (self.default if kinds is None else kinds)])
        return settings_list
