"""The settings mirror: a tree described in plain values, and a tree rebuilt from that description (SETTINGS.md,
The mirror)."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Callable, Iterator, cast, get_args, get_origin

from modules.utils import Color, Point2f, Rect

from .base_settings import BaseSettings
from .field import Access, Field
from .group import Group, _resolve_type
from .group_list import GroupList, Kind
from .pinned import Pinned
from .settings_list import SettingsList
from .widget import Widget

logger = logging.getLogger(__name__)

Values = dict[str, dict[str, Any]]      # path → field name → encoded value
Shapes = dict[str, list[list[str]]]     # a group list's path → its children's [id, kind name], in order

# The kinds a field's value can have, and a value of each for a rebuilt field's type.
_VALUE_KINDS: dict[type, str] = {
    bool: "bool", int: "int", float: "float", str: "str", Color: "color", Point2f: "point2f", Rect: "rect",
}
_TYPE_VALUES: dict[str, Callable[[], Any]] = {
    "bool": lambda: False, "int": lambda: 0, "float": lambda: 0.0, "str": lambda: "",
    "color": lambda: Color(0.0, 0.0, 0.0), "point2f": lambda: Point2f(0.0, 0.0), "rect": lambda: Rect(0.0, 0.0, 0.0, 0.0),
}
_ELEMENT_KINDS = ("bool", "int", "float", "str", "enum")

# The Field parameters carried as they are, and the ones that name another field of the same instance; `pinned`
# goes by its member's name.
_HINTS = ("min", "max", "step", "description", "label", "unit", "block", "width", "visible", "saved")
_REFERENCES = ("options", "drag", "seek", "reason")

_NO_WIRING: tuple[bool, bool, str | None] = (False, False, None)
_UNSENT = object()      # a value the other side does not hold


class Shown(str):
    """The text of a value whose type the mirror has no kind for; the panel shows it read-only."""


class MirrorSettings(BaseSettings):
    """A mirrored instance: it answers the wiring questions from the description, since the sharing
    itself happens in the tree it mirrors."""

    _wiring: dict[str, tuple[bool, bool, str | None]] = {}     # name → (shared, share source, label)

    def is_shared(self, name: str) -> bool:
        return self._wiring.get(name, _NO_WIRING)[0]

    def is_share_source(self, name: str) -> bool:
        return self._wiring.get(name, _NO_WIRING)[1]

    def wiring_label(self, name: str) -> str | None:
        return self._wiring.get(name, _NO_WIRING)[2]


# -- paths -------------------------------------------------------------------------------

def walk(root: BaseSettings, path: str = "") -> Iterator[tuple[str, BaseSettings]]:
    """Every instance of the tree with its path, the root first, in declaration order."""
    yield path, root
    for name, child in root.children.items():
        yield from walk(child, f"{path}.{name}" if path else name)


def find(root: BaseSettings, path: str) -> BaseSettings:
    """The instance at *path*; raises KeyError when the tree has none there."""
    settings = root
    for name in path.split(".") if path else []:
        settings = settings.children[name]
    return settings


def _field_at(settings: BaseSettings, path: str) -> Field:
    """The field a dotted *path* names below *settings*."""
    *parts, name = path.split(".")
    return find(settings, ".".join(parts)).fields[name]


# -- defaults ----------------------------------------------------------------------------

def default(root: BaseSettings, path: str, name: str) -> Any:
    """The starting value of field *name* at *path*: the outermost `Group(defaults=...)` above it, or the kind of a
    group list's child, that names it, as the tree is built, else the field's own default."""
    names: list[str] = path.split(".") if path else []
    settings = root
    for i, child in enumerate(names):
        rest: str = ".".join([*names[i + 1:], name])
        if isinstance(settings, SettingsList):
            defaults: Any = settings.kinds[settings.kind_of(child)].defaults
        else:
            group = getattr(type(settings), child, None)
            defaults = group.defaults if isinstance(group, Group) else {}
        if rest in defaults:
            return defaults[rest]
        settings = settings.children[child]
    return settings.fields[name].default


def reset(root: BaseSettings, path: str) -> None:
    """Set every field of the instance at *path*, its children's included, back to its starting value (`default`).
    An INIT or DISPLAY field, a button and a shared field keep their values: a shared field's value is set where it
    is shared from."""
    for sub_path, settings in walk(find(root, path), path):
        for name, field in settings.fields.items():
            if field.access is not Access.EDIT or field.widget is Widget.button or settings.is_shared(name):
                continue
            value = default(root, sub_path, name)
            if isinstance(value, list):
                value = list(value)
            setattr(settings, name, Shown(value) if field.type_ is Shown else value)


# -- the description ---------------------------------------------------------------------

def _kind(type_: Any) -> tuple[str, str | None, type[Enum] | None]:
    """A field type's kind, its list element's kind and its enum: ("list", "enum", Mode) for list[Mode]."""
    if get_origin(type_) is list:
        args = get_args(type_)
        element, _, enum_type = _kind(args[0]) if args else ("other", None, None)
        if element in _ELEMENT_KINDS:
            return "list", element, enum_type
        return "other", None, None
    if isinstance(type_, type) and issubclass(type_, Enum):
        return "enum", None, type_
    kind = _VALUE_KINDS.get(type_)
    return (kind, None, None) if kind is not None else ("other", None, None)


def encode_value(field: Field, value: Any) -> Any:
    """*value* as it travels: as a settings file holds it, or as its text for a type without a kind."""
    if field.type_ is Shown or _kind(field.type_)[0] == "other":
        return str(value)
    return field.encode(value)


def _label(member: Enum) -> str | None:
    label = getattr(member, "label", None)
    return label if isinstance(label, str) else None


def _member_kind(member: Enum) -> Enum | None:
    kind = getattr(member, "kind", None)
    return kind if isinstance(kind, Enum) else None


def _describe_enum(enum_type: type[Enum], enums: dict[str, Any]) -> str:
    """The enum's key in *enums*, described there once: each member's name, value, label and kind's name, and the
    key of the kinds' enum, described before it. A value that is not an int or a str travels as the member's index;
    only `min`/`max` filtering reads it."""
    key = f"{enum_type.__module__}.{enum_type.__qualname__}"
    if key not in enums:
        members = list(enum_type)
        kinds = [_member_kind(m) for m in members]
        kind_type = next((type(kind) for kind in kinds if kind is not None), None)
        kinds_key = _describe_enum(kind_type, enums) if kind_type is not None else None
        plain = all(isinstance(m.value, (int, str)) and not isinstance(m.value, bool) for m in members)
        enums[key] = {
            "name": enum_type.__name__,
            "members": [[m.name, m.value if plain else i, _label(m), kind.name if kind is not None else None]
                        for i, (m, kind) in enumerate(zip(members, kinds))],
            "kinds": kinds_key,
        }
    return key


def _describe_field(settings: BaseSettings, name: str, field: Field, enums: dict[str, Any]) -> dict[str, Any]:
    kind, element, enum_type = _kind(field.type_)
    references = {ref: getattr(field, ref) for ref in _REFERENCES}
    return {
        "name": name,
        "kind": kind,
        "element": element,
        "enum": _describe_enum(enum_type, enums) if enum_type is not None else None,
        "access": field.access.name,
        "widget": field.widget.name if kind != "other" else Widget.default.name,
        "default": encode_value(field, field.default),
        "hints": {hint: getattr(field, hint) for hint in _HINTS} | {"pinned": field.pinned.name if field.pinned is not None else None},
        "references": {ref: other.name if other is not None else None for ref, other in references.items()},
        "wiring": [settings.is_shared(name), settings.is_share_source(name), settings.wiring_label(name)],
    }


_GROUP_HINTS = ("description", "files", "pinned", "layers")      # the Group parameters carried as they are


def _encode_default(settings: BaseSettings, path: str, value: Any) -> Any:
    """A starting value of the field *path* names below *settings* as it travels; of a group list, its kinds' names."""
    *parts, name = path.split(".")
    owner: BaseSettings = find(settings, ".".join(parts))
    if isinstance(owner.children.get(name), SettingsList):
        return [kind.name if isinstance(kind, Enum) else kind for kind in value]
    return encode_value(owner.fields[name], value)


def _group_hints(settings: BaseSettings, name: str) -> dict[str, Any]:
    """The Group's hints and its defaults, or the GroupList's; `active_when` and the defaults with their values as
    they travel."""
    group = getattr(type(settings), name, None)
    if isinstance(group, GroupList):
        return {"description": group.description, "switch": group.switch,
                "default": [kind.name for kind in group.default]}
    if not isinstance(group, Group):
        return {}
    hints: dict[str, Any] = {hint: getattr(group, hint) for hint in _GROUP_HINTS}
    child: BaseSettings = settings.children[name]
    hints["defaults"] = {path: _encode_default(child, path, value) for path, value in group.defaults.items()}
    if group.active_when is not None:
        field_name, value = group.active_when
        hints["active_when"] = [field_name, encode_value(settings.fields[field_name], value)]
    return hints


def _describe_kinds(settings_list: SettingsList, enums: dict[str, Any], kinds: dict[str, Any]) -> str:
    """The key of the list's kinds in *kinds*, described there once: each kind's class, from an instance at its class
    defaults, and its starting values as they travel; a kind's own lists' kinds are described before it."""
    key: str = _describe_enum(settings_list.kind_type, enums)
    if key not in kinds:
        table: dict[str, Any] = {}
        for kind, spec in settings_list.kinds.items():
            instance: BaseSettings = spec.settings_type()
            table[kind.name] = {
                "settings": _describe_settings(instance, enums, kinds),
                "defaults": {path: _encode_default(instance, path, value) for path, value in spec.defaults.items()},
            }
        kinds[key] = table
    return key


def _describe_settings(settings: BaseSettings, enums: dict[str, Any], kinds: dict[str, Any]) -> dict[str, Any]:
    if isinstance(settings, SettingsList):     # its children are made from its kinds, by `shapes`
        return {"type": type(settings).__name__, "inactive": settings.inactive, "fields": [], "children": [],
                "kinds": _describe_kinds(settings, enums, kinds)}
    return {
        "type": type(settings).__name__,
        "inactive": settings.inactive,
        "fields": [_describe_field(settings, name, field, enums) for name, field in settings.fields.items()],
        "children": [[name, _describe_settings(child, enums, kinds), _group_hints(settings, name)]
                     for name, child in settings.children.items()],
    }


def describe(root: BaseSettings) -> dict[str, Any]:
    """The tree in plain values: every instance with its fields (visible or not), their hints and wiring, the enums
    they use, the kinds of its group lists, and the lists' children (`shapes`). ``build_mirror`` makes a tree from
    it; its values are ``values()``."""
    enums: dict[str, Any] = {}
    kinds: dict[str, Any] = {}
    tree = _describe_settings(root, enums, kinds)
    return {"enums": enums, "kinds": kinds, "root": tree, "shapes": shapes(root)}


# -- the mirror --------------------------------------------------------------------------

def _make_enum(description: dict[str, Any], enums: dict[str, type[Enum]]) -> type[Enum]:
    """The enum of *description*, its labels and kinds included; its kinds' enum is in *enums* already."""
    members: list[list[Any]] = description["members"]
    enum_type = cast(type[Enum], Enum(description["name"], [(name, value) for name, value, _, _ in members]))   # the functional API makes a class
    labels: dict[str, str] = {name: label for name, _, label, _ in members if label is not None}
    if labels:
        setattr(enum_type, "label", property(lambda member: labels.get(member.name)))
    kinds_key: str | None = description["kinds"]
    if kinds_key is not None:
        kind_type: type[Enum] = enums[kinds_key]
        kinds: dict[str, Enum] = {name: kind_type[kind] for name, _, _, kind in members if kind is not None}
        setattr(enum_type, "kind", property(lambda member: kinds.get(member.name)))
    return enum_type


def _make_field(description: dict[str, Any], enums: dict[str, type[Enum]]) -> Field:
    kind: str = description["kind"]
    type_value: Any
    if kind == "enum":
        type_value = next(iter(enums[description["enum"]]))
    elif kind == "list":
        element: str = description["element"]
        type_value = [next(iter(enums[description["enum"]]))] if element == "enum" else [_TYPE_VALUES[element]()]
    elif kind == "other":
        type_value = Shown("")
    else:
        type_value = _TYPE_VALUES[kind]()
    hints: dict[str, Any] = dict(description["hints"])
    pinned: str | None = hints.pop("pinned")
    field: Field = Field(type_value, access=Access[description["access"]], widget=Widget[description["widget"]],
                         pinned=Pinned[pinned] if pinned is not None else None, **hints)
    default: Any = description["default"]
    field.default = Shown(default) if kind == "other" else field._coerce(default)
    return field


def _make_kinds(table: dict[str, Any], enum_type: type[Enum], enums: dict[str, type[Enum]],
                kinds: dict[str, dict[Enum, Kind]]) -> dict[Enum, Kind]:
    """The kinds of a list from their description: each kind's class, and its starting values."""
    result: dict[Enum, Kind] = {}
    for name, kind in table.items():
        settings_type: type[MirrorSettings] = _make_class(kind["settings"], enums, kinds)
        defaults: dict[str, Any] = {}
        for path, value in kind["defaults"].items():
            field: Field | None = _resolve_type(settings_type, path)
            defaults[path] = field._coerce(value) if field is not None else value    # a list's kinds go by name
        result[enum_type[name]] = Kind(settings_type, defaults)
    return result


def _make_class(description: dict[str, Any], enums: dict[str, type[Enum]],
                kinds: dict[str, dict[Enum, Kind]]) -> type[MirrorSettings]:
    attributes: dict[str, Any] = {"__module__": __name__}
    fields: dict[str, Field] = {}
    wiring: dict[str, tuple[bool, bool, str | None]] = {}
    for field_description in description["fields"]:
        name: str = field_description["name"]
        fields[name] = attributes[name] = _make_field(field_description, enums)
        shared, source, label = field_description["wiring"]
        wiring[name] = (shared, source, label)
    for field_description in description["fields"]:
        for ref, other in field_description["references"].items():
            setattr(fields[field_description["name"]], ref, fields.get(other) if other is not None else None)
    for name, child, hints in description["children"]:
        hints = dict(hints)
        if "kinds" in child:
            list_kinds: dict[Enum, Kind] = kinds[child["kinds"]]
            enum_type: type[Enum] = enums[child["kinds"]]
            attributes[name] = GroupList(list_kinds, default=[enum_type[kind] for kind in hints["default"]],
                                         description=hints["description"], switch=hints["switch"])
            continue
        if "active_when" in hints:
            field_name, value = hints["active_when"]
            hints["active_when"] = (field_name, fields[field_name]._coerce(value))
        attributes[name] = Group(_make_class(child, enums, kinds), **hints)
    attributes["_wiring"] = wiring
    return type(description["type"], (MirrorSettings,), attributes)


def build_mirror(description: dict[str, Any]) -> BaseSettings:
    """A tree made from ``describe()``: its instances, fields, hints, labels, wiring and which are inactive, at the
    fields' defaults; ``apply`` gives it the values. Not initialized, so every field takes what it is sent."""
    enums: dict[str, type[Enum]] = {}
    for key, enum in description["enums"].items():     # a kinds' enum comes before the enum of its members
        enums[key] = _make_enum(enum, enums)
    kinds: dict[str, dict[Enum, Kind]] = {}
    for key, table in description["kinds"].items():    # a kind's own lists' kinds come before it
        kinds[key] = _make_kinds(table, enums[key], enums, kinds)
    root: BaseSettings = _make_class(description["root"], enums, kinds)()
    _mark_inactive(root, description["root"])
    apply_shapes(root, description["shapes"])
    return root


def _mark_inactive(settings: BaseSettings, description: dict[str, Any]) -> None:
    """Each instance of a tree inactive where its description says so."""
    if description["inactive"]:
        settings.set_inactive()
        return
    for name, child, _ in description["children"]:
        _mark_inactive(settings.children[name], child)


# -- group lists -------------------------------------------------------------------------

def _shape(settings_list: SettingsList) -> list[list[str]]:
    return [[id_, kind.name] for id_, kind, _ in settings_list.items()]


def shapes(root: BaseSettings) -> Shapes:
    """Every group list's children, [id, kind name] in order, by the list's path; an outer list before the lists
    inside its children."""
    return {path: _shape(settings) for path, settings in walk(root) if isinstance(settings, SettingsList)}


def apply_shapes(root: BaseSettings, shapes: Shapes) -> None:
    """Each list of *shapes* replaced by children of its kinds and ids, at their kinds' starting values; the values
    follow by `apply`. A list the tree does not hold, or a kind it does not have, is logged and skipped."""
    for path, items in shapes.items():
        try:
            settings_list = find(root, path)
            if not isinstance(settings_list, SettingsList):
                raise KeyError(path)
            settings_list.replace([(id_, kind) for id_, kind in items])
        except KeyError:
            logger.warning("No group list at '%s', or a kind it lacks; its children skipped", path, exc_info=True)


# -- values ------------------------------------------------------------------------------

def values(root: BaseSettings, path: str = "") -> Values:
    """Every field's value, encoded, by instance path; *root* sits at *path*."""
    return {
        sub_path: {name: encode_value(field, getattr(settings, name)) for name, field in settings.fields.items()}
        for sub_path, settings in walk(root, path)
    }


def apply(root: BaseSettings, values: Values) -> None:
    """Set the encoded *values* on the tree; a value the tree refuses is logged and skipped."""
    for path, fields in values.items():
        try:
            settings = find(root, path)
        except KeyError:
            logger.warning("No settings at '%s'; %d values skipped", path, len(fields))
            continue
        own: dict[str, Field] = settings.fields
        for name, value in fields.items():
            field = own.get(name)
            if field is None:
                logger.warning("No field '%s' at '%s'", name, path)
                continue
            try:
                setattr(settings, name, Shown(value) if field.type_ is Shown else value)
            except (TypeError, ValueError, AttributeError):
                logger.warning("Value %r for '%s' at '%s' refused", value, name, path, exc_info=True)


_Shape = list[tuple[str, str, BaseSettings]]    # a list's children: id, kind name, the child itself


def _held_shape(settings_list: SettingsList) -> _Shape:
    return [(id_, kind.name, child) for id_, kind, child in settings_list.items()]


def _same(a: _Shape | None, b: _Shape) -> bool:
    return a is not None and len(a) == len(b) and all(
        x[0] == y[0] and x[1] == y[1] and x[2] is y[2] for x, y in zip(a, b))


def _under(path: str, top: str) -> bool:
    return path == top or path.startswith(f"{top}.")


class ValueDiff:
    """The values of a tree that changed since they were last sent, encoded, and its group lists whose children
    changed (`lists`), which go first. Read on one thread."""

    def __init__(self, root: BaseSettings) -> None:
        self.root: BaseSettings = root
        self._entries: list[tuple[str, str, BaseSettings, Field]] = []
        self._index: dict[tuple[str, str], int] = {}
        self._sent: list[Any] = []
        self._lists: dict[str, tuple[SettingsList, _Shape | None]] = {}    # path → (list, children last sent)
        self._build(sent=True)

    def _build(self, sent: bool = False, written: str | None = None) -> None:
        """The entries and lists walked again. A value held before keeps what was sent of it; a new one counts as
        sent when *sent*, or under list *written*, else it is unsent. A list keeps the children last sent of it."""
        old_entries, old_sent, old_index = self._entries, self._sent, self._index
        old_lists = self._lists
        self._entries, self._sent, self._lists = [], [], {}
        for path, settings in walk(self.root):
            if isinstance(settings, SettingsList):
                held: tuple[SettingsList, _Shape | None] | None = old_lists.get(path)
                if sent or path == written:
                    self._lists[path] = (settings, _held_shape(settings))
                else:
                    self._lists[path] = (settings, held[1] if held is not None and held[0] is settings else None)
            for name, field in settings.fields.items():
                i: int | None = old_index.get((path, name))
                if sent or (written is not None and _under(path, written)):
                    value: Any = getattr(settings, name)
                elif i is not None and old_entries[i][2] is settings:
                    value = old_sent[i]
                else:
                    value = _UNSENT
                self._entries.append((path, name, settings, field))
                self._sent.append(value)
        self._index = {(path, name): i for i, (path, name, _, _) in enumerate(self._entries)}

    def lists(self) -> Shapes:
        """The group lists whose children differ from the last sent, with the lists inside them; the values of their
        children are unsent from here, so `changes` sends them after. They count as sent from here."""
        if all(_same(shape, _held_shape(settings_list)) for settings_list, shape in self._lists.values()):
            return {}
        self._build()
        changed: list[str] = [path for path, (settings_list, shape) in self._lists.items()
                              if not _same(shape, _held_shape(settings_list))]
        result: Shapes = {}
        for path, (settings_list, _) in self._lists.items():
            if any(_under(path, top) for top in changed):
                self._lists[path] = (settings_list, _held_shape(settings_list))
                result[path] = _shape(settings_list)
        for i, (path, _, _, _) in enumerate(self._entries):
            if any(_under(path, top) for top in changed):
                self._sent[i] = _UNSENT
        return result

    def list_written(self, path: str) -> None:
        """The other side changed list *path* (an add, remove or move), and it was done here: its children, and their
        values, count as sent."""
        self._build(written=path)

    def resend(self, path: str) -> None:
        """List *path* goes to the other side again, whole: what it holds there is not what it holds here."""
        held: tuple[SettingsList, _Shape | None] | None = self._lists.get(path)
        if held is not None:
            self._lists[path] = (held[0], None)

    def changes(self) -> Values:
        """The values that differ from the last sent, encoded by path; they count as sent from here."""
        changed: Values = {}
        for i, (path, name, settings, field) in enumerate(self._entries):
            value = getattr(settings, name)
            if value != self._sent[i]:
                self._sent[i] = value
                changed.setdefault(path, {})[name] = encode_value(field, value)
        return changed

    def written(self, path: str, name: str, value: Any) -> None:
        """The other side wrote the encoded *value*, and it was set here: what the tree now holds counts
        as sent, unless it is not that value (refused, or coerced to another), which then goes back."""
        i = self._index.get((path, name))
        if i is None:
            return
        _, _, settings, field = self._entries[i]
        held = getattr(settings, name)
        self._sent[i] = held if encode_value(field, held) == value else _UNSENT
