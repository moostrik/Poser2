# Settings

`modules/settings` holds the reactive settings every app and module is configured with: a tree of `BaseSettings`
classes, each a pure data container whose fields are declared as class attributes, read and written as plain
attributes, and bound to callbacks. The panel (`modules/panel`, [PANEL.md](../panel/PANEL.md)) is built from the
tree; the store saves and loads it.

## Fields

A `Field` is a descriptor declared on a `BaseSettings` subclass. Its type is inferred from its default; a list's
from its first element, or from `element` when the default is empty. A write is coerced to that type: an int becomes a
float, an enum is made from its name or value, a tuple or list builds a value object (`Color(r, g, b)`), a dict one
with `from_dict`; anything else raises `TypeError`. A bool never passes for an int or a float.

A write that changes the value fires the field's callbacks, a `utils.Broadcast` per field: called outside its
lock, a failing callback is logged and the others still run. A list is handed out as a copy, so a change in place fires nothing;
the whole list is written again.

Every keyword but `default`, `access`, `saved` and `element` is a panel hint (`min`, `max`, `step`, `description`,
`label`, `unit`, `block`, `width`, `visible`, `pinned`, `widget`, `options`,
`drag`, `seek`, `reason`): the
descriptor neither clamps nor checks against them. `block` starts a block, the fields that belong together, up to the
next `block`; `block=True` on its first field, with no text of its own. `width` is the columns a field spans in the panel's 12-column
grid, its widget's span when not given ([PANEL.md, The grid](../panel/PANEL.md#the-grid)). `widget` picks the control; `Widget.resolve` picks one from the
type when it is `Widget.default`, and a widget that cannot show the type is refused at declaration.
`saved=False` leaves the field out of the files. `pinned` (`Pinned.MAIN`) puts the field in the panel's pinned bar
too ([PANEL.md, The pinned bar](../panel/PANEL.md#the-pinned-bar)).

A new widget is a member of `Widget` with the types it shows in `_TYPES` (`modules/settings/widget.py`), a control
registered for it in the panel (`modules/panel/controls.py`), and, when it should be the pick for a type, a case in
`Widget.resolve`.

A button (`widget=Widget.button`) is a `Field[bool]` that stays `False`: `fire()` calls its callbacks with `True`,
down to the children it is shared to and up to its parent's field. A button is never saved.

## Access

`access` says who writes a field: whether the panel lets the user edit it, and whether it can change at all.

| Access      | The panel     | Live   | Written by                                   |
|-------------|---------------|--------|----------------------------------------------|
| `DISPLAY`   | shows it      | yes    | the code (a frame rate)                      |
| `EDIT`      | edits it      | yes    | the user                                     |
| `INIT`      | a fixed label | no     | the files and the constructor, until `initialize()` |

`EDIT` is the default. The panel shows a change of every field but an `INIT` one as it comes
([PANEL.md, How a value reaches the screen](../panel/PANEL.md#how-a-value-reaches-the-screen)), so a value the code
writes shows whatever its access says; `DISPLAY` says the code writes it. `DISPLAY` is a hint: the code may
write any field. `INIT` is enforced: after `initialize()` a write raises `AttributeError` and a load skips the field.

A value the user and the code both write is two fields: the user's `EDIT` setting, saved, and a `DISPLAY` field of the
value in use, which the code writes, declared right after it (a camera's `exposure` and `exposure_used`); one field
would have two owners, so a file would hold whatever the code wrote last.

## Groups and sharing

A `Group(SettingsClass)` declared on a class makes a child instance of it, reached as an attribute, which cannot be
replaced. Its keywords are panel hints but `defaults`, `share` and `files`: `description` is its panel text,
`pinned=False` keeps what it pins out of the pinned bar, `layers=True` makes its children the layers of the layer lists beside it
([PANEL.md, The layer lists](../panel/PANEL.md#the-layer-lists)), and `active_when=(field name, value)` makes it live only while
its parent's field holds that value. `files=True` gives a tab its own settings files ([The store](#the-store)).

`defaults` gives the child's own fields their starting values in this place in place of the class defaults, and by a
dotted path (`'runner.interval'`) those of a part inside it; the field's `default`, which the panel shows, stays the
class's. The mirror carries them with the group's hints, as a settings file holds them. `mirror.default` gives a
field's starting value, the outermost group's that names it, as construction applies them; `mirror.reset` sets an
instance and its children back to those values, skipping `INIT` and `DISPLAY` fields, buttons and shared fields, whose
value is set where it is shared from, as a write there would reach every field it is shared with.

`share` lists parent fields whose value a field in the child's subtree holds too: the child's field of the same
name, or by `field.as_('path')` the child's field of another name (`'fps'`) or a field of a part inside the child by a
dotted path (`'recorder.fps'`). One parent field may go to several targets in one group, so the owner of a value
shares it straight to every part that uses it and no group in between holds a copy. The share runs both ways: a
write to the owner sets every target, and a write to a target sets the owner, which sets the other targets. A
direct child gets the value as a constructor argument; a part inside it is built with the child and gets the value
right after. The two fields must have compatible types and be both `INIT` or both not; `validate_wiring` raises
`TypeError` at construction otherwise, and for a path that names no field. A field has one owner: a share to a
field that is shared already raises. A shared field is saved by its owner, under the owner's name, and left out of
the part's dict; a part saved alone keeps the values shared into it from outside. `wiring_label` names the owner on
the part and the paths on the owner; the mirror carries it to the panel.

A subclass lists its base's fields and groups first; a name it declares again keeps the base's place.

`set_inactive()` marks an instance and its children `inactive`: the code it configures does not run in this app (one
route of two). The app marks it at startup; it is not saved, and the panel shows it greyed and not editable. A group
with `active_when` is inactive also while its parent's field holds another value: the panel marks it on the mirror at
each change of that field (`controls.GroupActivity`), as which group runs follows from the user's choice alone, a
solver's by the solver picked. The mirror carries the hint's value as a settings file holds it. An app marks inactive
the parent of such a group or above, as the panel keeps the group inactive with its parent.

## Group lists

A `GroupList({kind: SettingsClass, ...})` declared on a class makes a child that is an ordered list of children
(`SettingsList`), each an instance of its kind's settings class, where a `Group` is one. The kinds are the members of
an enum of the app's; a kind's value may be `Kind(SettingsClass, defaults)`, its starting values in place of the class
defaults, by a dotted path into a part as `Group(defaults=...)` gives them. `default` names the kinds a new list holds,
and a parent's `Group(defaults={"layers": [...]})` names others for its list; `description` is its panel text and
`switch` names a bool field of the parent the panel shows at the list's title. The list cannot be replaced.

Each child has an id, unique in the tree and without a dot, made when it is added (`new_id`, random, so the app and the
panel can each make one). A child's path holds its id (`viewport_1.layers.<id>`), so a remove or a move does not shift
another child's, and a child moved into another list (`remove`, then `insert`) keeps its id and its values. `add`,
`insert`, `remove`, `move` and `replace` each change the list under its lock and then tell `on_change` a `ListChange`;
a child's own fields bind as any group's, and a component that binds a child unbinds it when the child goes. A reader
on another thread takes `items()` or `children`, copies. A new child takes its kind's starting values, the list's
inactive mark and, after `initialize()`, the lock on its `INIT` fields. Sharing inside a child's class works as in a
group; a share across the list's edge names no field and is refused.

A file holds a list as a list of `{"id", "kind", ...}` in order, each child's fields beside its id and kind.
`update_from_dict` replaces the children: each made new at its kind's starting values, then given its fields; one
without an id gets one, one of an unknown kind is logged and skipped.

## Serialization and `initialize()`

`to_dict()` gives the tree as plain values: each field by `Field.encode` (an enum by its name, a value object as its
dict), each child as a nested dict under its attribute name. It leaves out `DISPLAY` fields, buttons, `saved=False`
fields and a field shared from an owner inside the tree; it keeps `INIT` fields.

`update_from_dict(data)` sets the instance's own fields first, so a count field is current before the children
load, then each child's dict, then pushes the shared fields down again. An unknown key and a value that cannot be
coerced are logged and skipped, so one bad key does not stop the rest. `INIT` fields load only before
`initialize()`. A field a file does not hold keeps its default, so a new field's key goes only into the files that need
another value.

An app builds its tree, loads its default files, sets what its launcher decides (`sim_enabled`), then calls
`initialize()`, which locks the `INIT` fields of the whole tree. Every app's files depend on what these three do.

## The store

An app's root holds `setup`, and the panel shows a tab for each of its children. A tab declared
`Group(..., files=True)` has settings files of its own, apart from the setup's: in the flow apps `flow`, the flow chain,
so a look is chosen apart from the machine and the site. Setup and tabs are independent: the setup's file names no
tab file.

`SettingsStore`, made from the app's settings folder, keeps each part's named files in its own folder:

```
apps/<app>/data/settings/
    .default.json          the default file of each part, {"setup": "settings", "flow": "mattijs"}
    setup/<name>.json      the root without the tabs with files
    flow/<name>.json       the flow tab itself
```

`save(root, part, name)` writes a part from `root.to_dict()`, atomically (a temporary file, then a replace): a tab's
file is its dict, the setup's the root's dict without the tabs with files. `load(root, part, name)` loads a file
through `update_from_dict`, a tab's wrapped as `{"setup": {tab: data}}`, so loading one part leaves every other field
as it was. A shared field is in its parent's file only, so a tab's file holds nothing the setup shares into it. A part
not named in `.default.json` starts on the store's `fallback_name` (`studio`; deep_flow's `settings`, smile's
`Smile`). `load_default_files(root)` loads the setup first, then each tab with files; a part without its file is
logged and starts on its fields' defaults, and the panel's Save then writes the file. It raises `ValueError` for `files` on a group that is no
child of the setup. A name is refused when it is empty, holds a path separator or starts with a dot.

The panel shows each part's files in one file button ([PANEL.md, Settings files](../panel/PANEL.md#settings-files)).

## The mirror

The panel runs in its own process and never imports an app's settings classes, which pull in the app's whole stack.
`mirror.describe(root)` gives the tree as plain values (instances, fields, hints, labels, wiring, which instances are
inactive, each enum by its members, with each member's `label` and `kind` where the enum has them, each group list's
kinds in a `kinds` table, each kind's class once, and the lists' children as [id, kind] by the list's path,
`mirror.shapes`); `mirror.build_mirror` makes a tree of the same shape from it, its enums' members keeping their labels and kinds. A member's `kind` is a member of another enum of the app's, the kind it is a slot of ([PANEL.md](../panel/PANEL.md#the-layer-lists)). `mirror.values` and `mirror.apply` carry the
values, encoded as the files hold them and coerced by `Field.set` on arrival; `mirror.ValueDiff` gives the values
changed since the last send, and before them (`lists`) each group list whose children changed, whole, with every
value under it unsent; `mirror.apply_shapes` sets those on the other tree. A field is addressed by its instance's path, the child names from the root joined by
dots ("" for the root), and its name (`mirror.walk`, `mirror.find`).

## Measured

The cost of the settings writes (`BaseSettings.__setattr__`, a field's write through it; the part that looks for a
`property` setter in the class's MRO beside it), 2026-11-20, commit 7b787812, deep_flow `-sim` on its default files
(setup `studio`, flow `mattijs`), 30 s after a 25 s warm-up, 1771 render ticks; timed inside the write, so the
timing adds to it. The most frequent writes are the pinned readouts, each once a tick.

| Measure        | Total     | Per tick  | Per write |
|----------------|-----------|-----------|-----------|
| Writes         | 46 829    | 26.4      |           |
| A write        | 153.3 ms  | 0.087 ms  | 3.27 µs   |
| Its MRO scan   | 54.8 ms   | 0.031 ms  | 1.17 µs   |

Below 0.1 ms a tick, so no cache. A field's write looks in the fields first: the MRO scan runs only for a name
that is no field, so a field's write no longer pays its row (not measured again).
