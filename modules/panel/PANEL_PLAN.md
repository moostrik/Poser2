# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## Questions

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
