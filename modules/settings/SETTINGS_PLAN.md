# Settings plan

## A. Files by tab, not by root group

The problem today: the tree's shape decides which part of it has its own files. Every child of the root is a
root group, with its own folder, its own line in `.startup.json` and its own row of file controls in the panel's
header (`modules/panel/file_controls.py`, `page.header`). deep_flow and low_flow make `flow` a root group for this.
It then needs `after="setup.render.perception"`, which gives it no tab or card and shows its stages as cards in
the render tab. So the render tab mixes the render's monitors, saved with the setup, with the flow's stages,
saved in the flow file, and nothing on screen says which is which. The root also needs an `input_fps` only to
share it into `setup` and `flow`.

The design: a tab can have its own files, `Group(FlowSettings, files=True)` on a direct child of `setup`. Such a
tab keeps its subtree in `data/settings/<tab>/<name>.json`, and the setup's file holds everything else. Setup and
tabs stay independent: the setup's file names no tab file, and `.startup.json` names one file per part, as today.
The header keeps one row of file controls, the setup's; a tab with files has the same controls, smaller, in the
middle of the tab bar while it is selected. What a tab shows is what its file holds.

Seen in code:
- `SettingsStore.load` already wraps a file in the dict of its place (`{group: data}`) and calls
  `root.update_from_dict`. `save` already cuts its dict from `root.to_dict()`, the setup's by leaving out the other
  root groups. A tab one level down needs the same two moves under `setup`, so `initialize()`, `update_from_dict()`
  and `to_dict()` stay as they are.
- A shared field is left out of the child's dict (`to_dict`, `_exclude`), so a tab's file never holds what `setup`
  shares into it. Loading a flow file does not change `input_fps`, as today.
- The mirror carries `after` as a Group hint (`mirror._GROUP_HINTS`); the panel reads it in `page._after`,
  `placements`, `Tree.placed` and `pinned_bar`.
- The flow files (`apps/deep_flow/data/settings/flow/*.json`, `apps/low_flow/.../flow/settings.json`) hold the
  flow group itself, so they keep their folder and form; `.startup.json` keeps its keys (`setup`, `flow`).
- The setup files of deep_flow and low_flow hold the root's `"input_fps": 50.0` beside `"setup"`. hd_trio,
  white_space and smile have `setup` alone at the root and need no change to their files.
- `.startup.json` and `.ui_state.json` are git-ignored (`.gitignore`, `apps/**/data/settings/.*`).

Inferred:
- Tabs are siblings, so their names are unique and they cannot nest; the store needs no paths and no such checks.
- The flow's cards open in their default state once, since their keys in `.ui_state.json` change with their path.
- The render and flow tabs are tuned apart; the viewer panel picks monitors by path, so it lists both tabs' monitors.

Steps:

- A1 Tabs with files, and flow as a tab. Problem: files follow root groups, and `flow` is a root group placed by
  `after=`. Settings: `Group` takes `files: bool = False`, and the mirror carries it in place of `after`. The store
  takes each child of `setup` with `files` as a part: its file is wrapped as `{"setup": {tab: data}}` before
  `update_from_dict`, and cut from `to_dict()["setup"][tab]` on save. The setup's file is `to_dict()` without those
  tabs. `load_startup` loads the setup's file, then each tab's, and raises `ValueError` for a `files` on any other
  group. Apps: in deep_flow and low_flow `SetupSettings` gets `flow: Group(FlowSettings, share=[input_fps], files=True)` after
  `render`; the root `Settings` keeps `setup` alone, so its `input_fps` is owned by `setup`. `MONITORS`, the paths
  the viewer panel reaches the monitors by, become `setup.flow.*` (`viewers.monitors` is `READ`, so no file holds
  them); `main.py` passes `settings.setup.flow`; `scripts/depth_velocity_capture.py` the same. Panel:
  `Group.after` and `page._after`, `placements`, `Tree.placed` and the special case in `pinned_bar` go. The server
  answers a load or save for `setup` and each tab with files; `page.build_page` gives `header` the setup and each
  tab with files in place of the root's children, a row for each until A2. Files:
  in both apps' `setup/settings.json` the root's `"input_fps"` moves into `"setup"`; the flow files and
  `.startup.json` stay. Docs: SETTINGS.md (Groups, the store's section), PANEL.md, `modules/window/WINDOW.md` (no
  "root group"). Glossary: "A root group's named file" becomes "The setup's or a tab's named file: "settings file"; not "preset"". Tests:
  `modules/settings/tests/test_store.py`, `test_mirror.py`, `modules/panel/tests/test_tabs.py`, `test_link.py`,
  the apps' `test_settings_files.py` (every file loads with no warning), the guard tests.
- A2 The file controls go in the tab bar. Problem: the header has a row of file controls for each part, apart from
  the settings each one saves. The header keeps the setup's row. The tab bar's row of the active tab
  (`TabBar`: the hide toggles left, expand/collapse-all right) holds, in its middle, `file_controls(link, store, tab)`
  of the selected tab when it has files, in a compact size (dense, `size=sm`, a narrower dropdown); for another tab
  the middle stays empty. One `file_controls` with a compact option, not a second control. Docs: PANEL.md,
  SETTINGS.md. Tests:
  `modules/panel/tests/test_link.py`, `test_package.py`; the look is checked by the user in the app.

Rules touched:
- CLAUDE.md Settings, prefer not to change `initialize()`, `update_from_dict()`, `to_dict()`: kept, A1 changes only the store
- CLAUDE.md API evolution, remove obsolete pathways: A1 (`after=`, root groups, the root's `input_fps`)
- CLAUDE.md API evolution, keep settings files in sync: A1 (deep_flow and low_flow setup files)
- CLAUDE.md API evolution, update all call sites in the same change: A1
- CLAUDE.md Packages, code that does the same is written once: A2 (one `file_controls` for the setup and the tabs)
- `.claude/rules/panels.md`, an app's root may order its groups by use: A1 (flow after render)
- `.claude/rules/glossary.md`, "settings file": A1 (the setup's or a tab's named file)
- `.claude/rules/docs.md`, search the documents for references to a removed term: A1 (WINDOW.md)
