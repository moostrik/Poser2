"""Group, the descriptor that declares a child settings instance on a parent (SETTINGS.md, Groups and sharing)."""

from typing import TYPE_CHECKING, Any, Generic, Mapping, TypeVar, overload, Sequence

from .field import Field, FieldAlias, Access

if TYPE_CHECKING:
    from .base_settings import BaseSettings

T = TypeVar("T")


class Group(Generic[T]):
    """The descriptor that declares a child settings instance on a parent.

    Parameters
    ----------
    settings_type : type[T]
        The settings class the child is an instance of.
    share : list of Field or FieldAlias, optional
        Parent fields whose values are shared into the child's subtree: to the
        child's field of the same name, or by ``field.as_('path')`` to a field
        of the child or, by a dotted path, of a part inside it; one parent
        field may go to several targets.  Sharing is bidirectional: parent
        writes propagate to the targets, and a target's write propagates
        upward to the parent (and fans out to the other targets).
    description : str, optional
        One short line of panel text: what the child is. A GUI hint, as a
        field's description.
    files : bool, optional
        For a child of the setup, a tab: it has settings files of its own, and
        the setup's file leaves it out (SETTINGS.md, The store).
    pinned : bool, optional
        False keeps what the child and its children pin out of the pinned
        bar. A GUI hint.
    layers : bool, optional
        Its children are the layers of the layer lists (``Widget.layer_list``)
        in its siblings: it has no card of its own, and each child's card
        opens in its row of a list. A GUI hint.
    overlay : bool, optional
        In a layer's row of a layer list, the child opens in an overlay from
        an icon in the row, not in the row's body. A GUI hint.
    defaults : mapping of field name to value, optional
        The child's own fields' starting values in this place, in place of
        their class defaults, or by a dotted path those of a part inside it
        (a shared field takes the parent's value). The
        field's own ``default``, which the panel shows, stays the class's.
    active_when : (field name, value), optional
        The child is live only while the parent's field of that name holds
        that value, and inactive otherwise, as ``set_inactive`` marks it: a
        solver's group by the solver picked. A GUI hint.
    """

    def __init__(
        self,
        settings_type: type[T],
        *,
        share: Sequence[Field | FieldAlias] | None = None,
        description: str = "",
        files: bool = False,
        pinned: bool = True,
        layers: bool = False,
        overlay: bool = False,
        defaults: Mapping[str, Any] | None = None,
        active_when: tuple[str, Any] | None = None,
    ):
        self.settings_type = settings_type
        self.description: str = description
        self.files: bool = files
        self.pinned: bool = pinned
        self.layers: bool = layers
        self.overlay: bool = overlay
        self.defaults: dict[str, Any] = dict(defaults) if defaults else {}
        self.active_when: tuple[str, Any] | None = active_when
        self._share_refs: list[Field | FieldAlias] = list(share) if share else []
        self.share_map: dict[str, list[str]] = {}  # parent field → paths into the child's subtree
        self.name = ""

    def __set_name__(self, owner: type, name: str):
        self.name = name
        for ref in self._share_refs:
            if isinstance(ref, FieldAlias):
                parent_name, path = ref.field.name, ref.path
            else:
                parent_name, path = ref.name, ref.name
            self.share_map.setdefault(parent_name, []).append(path)

    @overload
    def __get__(self, obj: None, objtype: type) -> 'Group[T]': ...
    @overload
    def __get__(self, obj: 'BaseSettings', objtype: type) -> T: ...

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return obj._children[self.name]

    def __set__(self, obj: 'BaseSettings', value):
        raise AttributeError(
            f"Cannot replace group '{self.name}' — mutate its fields instead"
        )

    # -- Helpers used by Settings.__init__ -----------------------------------

    def validate_wiring(self, owner: 'BaseSettings') -> None:
        """Check that every share's parent field exists, that its path resolves to a field in the child's subtree,
        and that the two have matching types and compatible access levels.

        Raises ``TypeError`` if:

        - a parent field name is not found on the parent
        - a path does not resolve to a field of the child or of a part inside it
        - the field types don't match
        - one side is ``INIT`` and the other is not (INIT must be symmetric)
        - ``active_when`` names a field the parent does not have
        - a dotted default's path does not resolve to a field of a part inside the child
        """
        for path in self.part_defaults():
            if _resolve_type(self.settings_type, path) is None:
                raise TypeError(
                    f"{type(owner).__name__}.{self.name}: default path '{path}' "
                    f"does not resolve to a field in {self.settings_type.__name__}"
                )
        if self.active_when is not None and self.active_when[0] not in owner._fields:
            raise TypeError(
                f"{type(owner).__name__}.{self.name}: active_when field '{self.active_when[0]}' "
                f"not found on parent {type(owner).__name__}"
            )
        for parent_name, paths in self.share_map.items():
            if parent_name not in owner._fields:
                raise TypeError(
                    f"{type(owner).__name__}.{self.name}: share field '{parent_name}' "
                    f"not found on parent {type(owner).__name__}"
                )
            parent_field = owner._fields[parent_name]
            for path in paths:
                child_field = _resolve_type(self.settings_type, path)
                if child_field is None:
                    raise TypeError(
                        f"{type(owner).__name__}.{self.name}: share path '{path}' "
                        f"does not resolve to a field in {self.settings_type.__name__}"
                    )
                pt, ct = parent_field.type_, child_field.type_
                if not (issubclass(pt, ct) or issubclass(ct, pt)):
                    raise TypeError(
                        f"{type(owner).__name__}.{self.name}: type mismatch for share field "
                        f"'{parent_name}' → '{path}' — parent {pt.__name__} "
                        f"!= child {ct.__name__}"
                    )
                p_init = parent_field.access is Access.INIT
                c_init = child_field.access is Access.INIT
                if p_init != c_init:
                    raise TypeError(
                        f"{type(owner).__name__}.{self.name}: access mismatch for share field "
                        f"'{parent_name}' → '{path}' — parent is "
                        f"{parent_field.access.name} but child is {child_field.access.name}. "
                        f"Shared fields must both be INIT or both be non-INIT."
                    )

    def build_share_kwargs(self, owner: 'BaseSettings') -> dict:
        """Build constructor kwargs from the group's defaults and the parent's values shared to the child's own
        fields; a path into a part inside the child is pushed after the child is built."""
        kwargs = {name: value for name, value in self.defaults.items() if "." not in name}
        for parent_name, paths in self.share_map.items():
            if parent_name in owner._fields:
                for path in paths:
                    if "." not in path:
                        kwargs[path] = owner._values[parent_name]
        return kwargs

    def part_defaults(self) -> dict[str, Any]:
        """The defaults of fields of a part inside the child, by their dotted paths; given after the child is built."""
        return {path: value for path, value in self.defaults.items() if "." in path}


def _resolve_type(settings_type: type, path: str) -> Field | None:
    """The field *path* names in *settings_type*'s subtree, by its classes' descriptors; None when it names none."""
    *groups, field_name = path.split(".")
    for name in groups:
        descriptors: dict[str, Any] = getattr(settings_type, "_descriptors", {})    # a BaseSettings subclass's map
        group = descriptors.get(name)
        if not isinstance(group, Group):
            return None
        settings_type = group.settings_type
    field = getattr(settings_type, "_descriptors", {}).get(field_name)
    return field if isinstance(field, Field) else None
