# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## B. The viewport panel

The viewports are four layer lists (`LayerList`) beside the monitors' group of layers; the panel builds them for
any `Widget.layer_list` fields of one settings instance. Checks per step: the panel tests and pyright; he opens the
panel.

B1. A row of chips, one per kind, to drag layers in. Today a layer is added only by its list's add icon, whose menu
lists every member, so each kind shows twice (View 0, View 1, … Fluid 0, Fluid 1), and a member in two viewports is
one layer with one settings set. The members of one kind are its slots: each keeps its own settings, saved as
today (`monitors.fluid_0`, `monitors.fluid_1`), and the pool stays two slots a kind.
- Kind: a member's `kind` property names its kind, an enum of the app's (`FLUID` for `FLUID_0` and `FLUID_1`), the
  way a member's `label` names its text; the mirror sends it with each member (`_describe_enum`). A member without
  `kind` is a kind of its own (Final, Time series). Why: the enum is the one place that declares the members, so the
  kind sits beside them, and no name is parsed.
- Chips: above the layer lists of one settings instance a row of chips, one per kind, in the enum's order: 28 px
  pills, 13 px text with a grip icon, the field fill and the field edge. A chip is dragged into any list (SortableJS
  `group` with `pull: "clone"`, the lists `put: true`); the drop takes the kind's first slot that is in no list and
  puts it at the event's new index; the list removes the copy SortableJS dropped and builds its rows from its
  value. Whether NiceGUI's `make_sortable` reports an add with its target list and index is checked first. A kind
  whose slots are all in lists shows its chip dim and refuses a drop.
- A slot that a settings file has in two lists stays so, one layer drawn twice; new drops and adds take only free
  slots.
- The add row at a list's end goes: a bare `add` icon (Material Icons Outlined, the row's icon size) at the right
  of the list's title row opens a menu of the kinds and takes the next free slot, at the top. The "New viewport"
  row (B4) keeps its own add icon.
- A row keeps its slot's name ("Fluid 0", "Fluid 1"); a removed row frees its slot, which keeps its settings.
- The Monitor enums of deep_flow, low_flow and hd_trio, the three apps with layer lists, get their kinds.
- Documents: PANEL.md (the chips), SETTINGS.md (an enum member's `kind`), RENDER.md#viewports (the slots).

B2. A layer's advanced settings in an overlay. Today a monitor's `advanced` group, and the fluid's `orbit` in it, are
boxed groups inside the open layer with 14 px bold titles, louder than the layer's 13 px name, two or three boxes deep
in a list half the tab wide. A group a layer's settings declare `Group(..., overlay=True)` is not built in the
layer's body: a `tune` icon (Material Icons Outlined, the row's icon size) beside remove and the grip opens it in an
overlay anchored at the row, titled "<layer> · <group>" ("Fluid 0 · advanced"), its fields and groups built as in a
tab, `orbit` a fold in it. The overlay stays open while its sliders are dragged and closes on a click outside or on
its close icon. A red `restart_alt` icon in its title row asks "Reset <layer> · <group> to defaults?"
(`dialog.confirm`, the destructive action) and sets every field in it, its groups' included, back to its default:
the field's, or the `Group(defaults=...)` value, which the mirror then carries with the group's hints
(`_GROUP_HINTS`). An INIT or DISPLAY field keeps its value; a shared field is skipped, since its value is set where
it is shared from and a write would reach every field it is shared with. The panel has no such action yet. The
monitors' `advanced` (2D and 3D) declare it; the open layer shows texture and view. Documents: PANEL.md (the overlay, the reset), SETTINGS.md (the `overlay` hint).

B3. A list's title at a group title's size. Today a list's title is 13 px grey, quieter than its rows. Its name
becomes 14 px bold white, as a group's title; the note after it ("· output") stays 13 px grey. Document: PANEL.md.

B4. Only the viewports in use. Today the panel always shows the four lists, though the render gives space only to
viewport 0 and the viewports that hold a monitor (`Viewports.update`). The panel shows viewport 0 (the output), each
list that holds a monitor, and after them one empty list, the first empty viewport field: one row high (40 px),
a dashed edge, an `add` icon, "New viewport" and after it the hint "· drag new layer here" in grey; a chip dropped or a monitor added into it makes it a viewport. A
list emptied by removing its last row disappears, viewport 0 always shows; with all four in use there is no new
list. The lists keep their fields and their saving; no settings, mirror or render change. The maximum stays the
`Viewport` enum's four. Document: PANEL.md.

B5. A layer's main choices in its row. With `advanced` in an overlay (B2), an open layer holds only two 40 px
fields, texture and view. A layer row shows them inline instead: after the name, a compact dropdown for each of the
layer's own fields outside its overlay group (12 px text, 24 px high, field fill and edge, `arrow_drop_down`), then
tune, remove and grip; a row no longer folds open, and its fold arrow goes. Document: PANEL.md.

## C. Group colors

Today each top group takes one of five Primer hues by its position (`poser-hue-N`, panel.css) and every group inside
it carries the same hue in its edge and tint; the colors are loud, and a big group's subgroups all look alike. Checks
per step: the panel tests (C2 also the state's round trip) and pyright; he opens the panel.

C1. Every group is neutral. The position hues and their tints go: a group's edge is grey, its fill grey by depth as
today, its title white. The controls keep the one accent, blue. `GROUP_HUES` (controls.py) and the page's
`hue=position` go; the `poser-hue-N` classes stay for C2's palette, and the root's `--poser-hue` stays blue for the
active tab and a held row. Document: PANEL.md.

C2. A group or subgroup is highlighted from the panel. A `palette` icon (Material Icons Outlined) at the right of a
group's title row, the title itself still folding, opens a menu of a muted palette of even lightness in OKLCH (near
L 0.76, C 0.11), and "none": today's blue, purple and teal in calmer form and a few hues between them, none near
amber, red or green, which mark a status or an action. The pick colors that group's edge and gives it a faint tint;
the groups inside it stay neutral unless highlighted themselves, and the controls inside it (sliders, switches, its
groups' included) take the highlight's hue in place of the accent blue, as they take a group's hue today. The pick is
kept in the panel's state file (`PanelState`) by the group's path, per app, beside its fold state; a path that no
longer exists is ignored. Document: PANEL.md.

Rule question for the Rules thread: panel-look.md says hue marks only what is on, chosen or how much, and that a hue
comes from the group a widget sits in; a highlight is neither.

## D. Unsaved marks

D1. Today `SettingsFile._differs` stops at the first value that differs from the loaded file and returns a bool;
only the file button and its menu row turn amber, so where a change is cannot be seen. `_differs` returns the set
of the changed fields' paths and `changed` is that set not being empty; it runs at the same moments (the file check
after a write). SettingsFile tells `on_change` when the set changes; the page binds each tab, group box, layer row
and control to it and unbinds them on teardown. The marks are amber, a status:
- a tab's name while its part's set is not empty, the active tab's included;
- a group's title or a layer row's name while a path under it is in the set, folded or open;
- a field's name in place of grey while its path is in the set;
- a layer's `tune` icon while a path in its overlay's group is in the set.

Each marked element takes its settings path from the tree (`mirror.walk`), apart from its panel-state key; a layer
row's path is its monitor's (`monitors.fluid_0`), not its list's.

Save, Revert and a load read the file again, so every mark clears. Fields that are not saved (`saved=False`,
DISPLAY, buttons) are never compared and INIT fields are skipped, as today; a shared value marks its source only,
since a file holds only the source; a list field (a layer list) is marked whole; a part with no file loaded marks
only its tab. Document: PANEL.md (the marks). Checks: `test_settings_file` (the set of paths, cleared by save and
load), the panel tests and pyright; he opens the panel.

## The rules it touches

- A document describes what is built: B1, B2, B3, C1, C2, D1
- The look is CSS written once, not set per control: B1, B2, B3, C1, C2, D1
- A small icon is a bare Material icon, one size, no box: B1, B2, C2
- Grey text is a name: B3, D1
- Green, amber and red mark a status or an action, nothing else: D1
- Components that `bind()` must `unbind()` the same callbacks on teardown: D1
- The hue comes from the panel or group the widget sits in: C1, C2 (rule question)
- Hue marks what is on, chosen or how much, and what you hold while you hold it; nothing else marks it: C2 (rule question)
