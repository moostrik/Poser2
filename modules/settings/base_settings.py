"""BaseSettings, the reactive data container every settings class derives from (SETTINGS.md)."""

import copy
import logging
import threading
from typing import Any, ClassVar, Iterator

from modules.utils import Broadcast

from .field import Field, Access
from .group import Group
from .widget import Widget

logger = logging.getLogger(__name__)

_DEPRECATED: set[tuple[str, str]] = set()      # the READWRITE fields warned of, by class and name, once a run


class BaseSettings:
    """A reactive data container: its `Field` and `Group` class attributes are its values and its children."""

    # The class's fields and groups by name, base classes' first; a name a subclass declares again keeps the base's
    # place and takes the subclass's descriptor. Built once per class (`__init_subclass__`).
    _descriptors: ClassVar[dict[str, Field | Group]] = {}
    _callbacks: dict[str, Broadcast[[Any]]]     # each field's bound callbacks, called with its new value

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        mro: tuple[type, ...] = cls.__mro__
        names: dict[str, None] = {}
        for klass in reversed(mro):
            for name, value in vars(klass).items():
                if not name.startswith("_") and isinstance(value, (Field, Group)):
                    names.setdefault(name, None)
        descriptors: dict[str, Field | Group] = {}
        for name in names:
            value = next(vars(klass)[name] for klass in mro if name in vars(klass))
            if isinstance(value, (Field, Group)):
                descriptors[name] = value
        cls._descriptors = descriptors

    def __init__(self, **kwargs):
        object.__setattr__(self, "_initialized", False)
        object.__setattr__(self, "_share_down", {})     # name → [(part, part's name, path from here), ...]
        object.__setattr__(self, "_share_up", {})        # name → (owner, owner's name)
        object.__setattr__(self, "_fields", {})
        object.__setattr__(self, "_values", {})
        object.__setattr__(self, "_callbacks", {})
        object.__setattr__(self, "_locks", {})
        object.__setattr__(self, "_children", {})
        object.__setattr__(self, "_inactive", False)

        group_names: dict[str, Group] = {}
        for attr_name, attr_value in type(self)._descriptors.items():
            if isinstance(attr_value, Field):
                self._fields[attr_name] = attr_value
                default = attr_value.default
                self._values[attr_name] = copy.deepcopy(default) if isinstance(default, list) else default
                self._callbacks[attr_name] = Broadcast(name=f"setting '{type(self).__name__}.{attr_name}'")
                self._locks[attr_name] = threading.Lock()
            elif isinstance(attr_value, Group):
                group_names[attr_name] = attr_value

        # Apply kwargs (init_only fields are still writable here)
        for name, value in kwargs.items():
            if name not in self._fields:
                raise TypeError(
                    f"{type(self).__name__}() got unexpected keyword argument '{name}'"
                )
            self._fields[name].set(self, value)

        # Create children from Group descriptors (after kwargs so shared fields have updated values)
        for attr_name in group_names:
            group_desc = group_names[attr_name]
            group_desc.validate_wiring(self)
            share_kwargs = group_desc.build_share_kwargs(self)
            child = group_desc.settings_type(**share_kwargs)
            self._children[attr_name] = child
            # A part inside the child takes its defaults now, before the shares, so a shared field keeps the parent's
            for path, value in group_desc.part_defaults().items():
                *parts, part_name = path.split(".")
                part = child
                for name in parts:
                    part = part._children[name]
                part._fields[part_name]._apply(part, value, from_parent=True)
            # Wire sharing both ways; a part inside the child gets its value now, the child got it as a kwarg
            for parent_name, paths in group_desc.share_map.items():
                for path in paths:
                    *parts, part_name = path.split(".")
                    part = child
                    for name in parts:
                        part = part._children[name]
                    if part_name in part._share_up:
                        source, source_name = part._share_up[part_name]
                        raise TypeError(
                            f"{type(self).__name__}.{attr_name}: share path '{path}' is shared already "
                            f"from {type(source).__name__}.{source_name}"
                        )
                    self._share_down.setdefault(parent_name, []).append((part, part_name, f"{attr_name}.{path}"))
                    part._share_up[part_name] = (self, parent_name)
                    if parts:
                        part._fields[part_name]._apply(part, self._values[parent_name], from_parent=True)

    # -- Attribute access guard ----------------------------------------------

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        field = self._fields.get(name)
        if field is not None:
            field.set(self, value)
            return
        # A name the class declares with a setter (a property, a Group, which refuses a replacement): Python's own
        if hasattr(getattr(type(self), name, None), "__set__"):
            object.__setattr__(self, name, value)
            return
        raise AttributeError(
            f"'{type(self).__name__}' has no setting '{name}'"
        )

    def __getattr__(self, name: str) -> Any:
        """A name that is no field, group or attribute: refused."""
        raise AttributeError(
            f"'{type(self).__name__}' has no setting '{name}'"
        )

    def __delattr__(self, name):
        if name.startswith("_"):
            object.__delattr__(self, name)
            return
        raise AttributeError(
            f"Cannot delete setting '{name}'"
        )

    # -- Field access --------------------------------------------------------

    @property
    def fields(self) -> dict[str, Field]:
        """Read-only view of all Field descriptors, keyed by name."""
        return dict(self._fields)

    @property
    def actions(self) -> dict[str, Field]:
        """Read-only view of all Widget.button fields, keyed by name."""
        return {n: f for n, f in self._fields.items() if f.widget == Widget.button}

    @property
    def children(self) -> dict[str, 'BaseSettings']:
        """Read-only view of all child instances, keyed by name."""
        return dict(self._children)

    @property
    def inactive(self) -> bool:
        """Whether the code it configures does not run in this app; set by the app at startup, not saved."""
        return self._inactive

    def set_inactive(self, inactive: bool = True) -> None:
        """Marks it and its children inactive, or active again."""
        object.__setattr__(self, "_inactive", inactive)
        for child in self._children.values():
            child.set_inactive(inactive)

    def is_shared(self, name: str) -> bool:
        """Return True if *name* is shared from the parent into this instance."""
        return name in self._share_up

    def is_share_source(self, name: str) -> bool:
        """Return True if *name* shares its value to one or more children."""
        return name in self._share_down

    def wiring_label(self, name: str) -> str | None:
        """Return a short human-readable label describing the wiring of *name*.

        Returns ``None`` for locally-owned fields with no wiring.
        """
        if name in self._share_up:
            parent, parent_name = self._share_up[name]
            parent_type = type(parent).__name__
            return f"Shared from {parent_type}.{parent_name}"
        if name in self._share_down:
            return f"Shares to {', '.join(path for _, _, path in self._share_down[name])}"
        return None

    # -- Callback registration -----------------------------------------------

    def bind(self, field: 'Field', callback) -> None:
        """Register *callback* for *field* (`MySettings.exposure`), called with each new value."""
        if field.name not in self._fields:
            raise KeyError(
                f"'{type(self).__name__}' has no setting '{field.name}'"
            )
        field.bind(self, callback)

    def unbind(self, field: 'Field', callback) -> None:
        """Remove a previously registered callback for a field."""
        field.unbind(self, callback)

    def bind_all(self, callback) -> None:
        """Register *callback* on every field in this instance."""
        for field in self._fields.values():
            field.bind(self, callback)

    def unbind_all(self, callback) -> None:
        """Remove *callback* from every field in this instance."""
        for field in self._fields.values():
            field.unbind(self, callback)

    # -- Serialization -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The tree as plain values: every field but `DISPLAY` ones, buttons and `saved=False` ones, a field shared
        from an owner inside the tree left to that owner."""
        return self._to_dict(set(self._ids()))

    def _ids(self) -> Iterator[int]:
        yield id(self)
        for child in self._children.values():
            yield from child._ids()

    def _to_dict(self, inside: set[int]) -> dict[str, Any]:
        result = {}
        for name, field in self._fields.items():
            upward = self._share_up.get(name)
            if upward is not None and id(upward[0]) in inside:
                continue
            if field.access is Access.DISPLAY or field.widget == Widget.button or not field.saved:
                continue
            result[name] = field.to_json_value(self)
        for name, child in self._children.items():
            result[name] = child._to_dict(inside)
        return result

    def initialize(self) -> None:
        """Lock the tree's `INIT` fields: from here a write raises and a load skips them. Warns once a run of each
        field still declared `READWRITE`, which is deprecated (SETTINGS.md, Access)."""
        object.__setattr__(self, '_initialized', True)
        for name, field in self._fields.items():
            key: tuple[str, str] = (type(self).__name__, name)
            if field.access is Access.READWRITE and key not in _DEPRECATED:
                _DEPRECATED.add(key)
                logger.warning("%s.%s is READWRITE, which is deprecated: split it into the user's setting and a DISPLAY "
                               "field of the value in use", *key)
        for child in self._children.values():
            child.initialize()

    def update_from_dict(self, data) -> None:
        """Set the fields *data* holds, own fields first, then each child's; an unknown key or a bad value is
        logged and skipped."""
        # Pass 1: update own fields (so count fields like num_cams are current)
        child_data = {}
        for name, raw in data.items():
            if name in self._children:
                child_data[name] = raw
            elif name in self._fields:
                field = self._fields[name]
                if field.access is Access.INIT and self._initialized:
                    continue
                try:
                    field.from_json_value(self, raw)
                except (TypeError, ValueError) as exc:
                    logger.warning(
                        "%s.update_from_dict: skipping '%s' — %s",
                        type(self).__name__, name, exc,
                    )
            else:
                logger.warning(
                    "%s.update_from_dict: ignoring unknown key '%s'",
                    type(self).__name__, name,
                )

        # Pass 2: forward child data
        for name, raw in child_data.items():
            child = self._children[name]
            if isinstance(raw, dict):
                child.update_from_dict(raw)
            else:
                logger.warning(
                    "%s.update_from_dict: expected dict for child '%s' — skipping",
                    type(self).__name__, name,
                )
        # Re-propagate shared fields to children after own fields are updated
        self._propagate_shared()

    # -- Share propagation ---------------------------------------------------

    def _propagate_shared(self) -> None:
        """Every shared field's value pushed down into the children."""
        for parent_name in self._share_down:
            self._propagate_shared_field(parent_name)

    def _propagate_shared_field(self, parent_name: str) -> None:
        """One shared field's value pushed down into the children it is shared to; a child's `INIT` field after
        `initialize()` keeps its own."""
        if parent_name not in self._share_down or parent_name not in self._fields:
            return
        value = self._values[parent_name]
        for part, part_name, _ in self._share_down[parent_name]:
            part_field = part._fields.get(part_name)
            if part_field is None or (part_field.access is Access.INIT and part._initialized):
                continue
            part_field._apply(part, value, from_parent=True)

    def _propagate_upward_field(self, child_name: str) -> None:
        """A shared field's value written into the parent it is shared from, which shares it on with its other
        children and its own parent; a parent's `INIT` field after `initialize()` keeps its own."""
        upward = self._share_up.get(child_name)
        if upward is None:
            return
        parent, parent_name = upward
        parent_field = parent._fields.get(parent_name)
        if parent_field is None or (parent_field.access is Access.INIT and parent._initialized):
            return
        parent_field._apply(parent, self._values[child_name])

    # -- Equality ------------------------------------------------------------

    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        if self._values != other._values:
            return False
        for name, child in self._children.items():
            if child != other._children.get(name):
                return False
        return True

    __hash__: None = None  # mutable — unhashable

    # -- Repr ----------------------------------------------------------------

    def __repr__(self):
        parts = []
        for name, field in self._fields.items():
            if field.visible:
                value = self._values[name]
                parts.append(f"{name}={value!r}")
        for name, child in self._children.items():
            parts.append(f"{name}={type(child).__name__}(...)")
        class_name = type(self).__name__
        return f"{class_name}({', '.join(parts)})"
