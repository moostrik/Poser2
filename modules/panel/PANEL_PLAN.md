# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. Presets

The work changes `modules/settings` too (`Group`, `SettingsStore`); SETTINGS.md follows.

1. **A group can take presets.** A group's values can be saved only as part of a "part": the setup, or a tab
   declared `Group(..., files=True)`, which must be a child of the setup (`SettingsStore.validate_tree`). So the
   viewports are a tab of their own only to be saved apart, and a group deeper in the tree cannot be saved at all.
   A group declared `Group(..., presets=True)`, at any depth, takes presets: named files of its values, kept per
   settings class, so a preset saved on one instance loads on any instance of the class. `SettingsStore` keeps them
   in `<app>/data/presets/<SettingsClass>/<name>.json`: `presets(cls)` lists them, `save_preset(root, path, name)`
   writes the group at *path* from `to_dict`, atomically, `load_preset(root, path, name)` writes only that group
   (`update_from_dict` on it), `delete_preset(cls, name)`. A preset has no default file. Presets nest: a group inside
   a group with presets may take presets too; loading the outer preset sets the inner group's values with it, the
   inner menu sets only the inner group.
2. **One menu for files and presets.** The header's file menu (`file_button`) and a preset menu are one component,
   one look: a grey heading over the names, the loaded one checked, a tap loads it (a settings file after "Discard
   changes?" when its values differ, a preset at once), a red delete icon at a row's right; then Save, Save as… and their icons. Save overwrites the
   loaded name, and with none it is Save as. A pick of the loaded name reloads it, so no Revert item. The settings
   file's menu adds only "Set as default". The panel's link gets a preset load and save beside the file's
   (`SettingsLink`, `server.py`), so the app's process reads and writes the files as it does now. The settings file
   holds values only, never which preset is loaded: a preset saved over later does not change a settings file. A
   preset menu's check marks the preset last loaded or saved in this panel session (the panel's state, not saved);
   it stays checked and is the Save target, and Save writes the group's current values to it. The check is one per
   group path, held by the panel process and shared by every client, as the settings file's is. A preset has no
   unsaved mark: amber means only "differs from the saved settings file". The Save as dialog's Save is green today,
   the only main action (`ActionRole.MAIN`, file_button.py), and a dialog's other actions are white or red, so green
   marks one button alone (his word: inconsistent). It becomes a plain white button; `ActionRole.MAIN` goes with its
   CSS (`--poser-action-main`, `.q-btn.poser-action-main` and the comment naming Save and Load) and PANEL.md's
   sentence on it (The colors); the unused `.poser-icon-destructive` (panel.css) goes too.
3. **The preset icon sits where the group's title is.** A group box with presets gets a preset icon in its title
   line after its line (`GroupBox.title_end`), a tab with presets in the tab row's actions beside the init toggle and
   expand/collapse-all; both open the menu of A2. Loading a preset marks the settings file unsaved (amber) where the
   values differ, as any change does.
4. **The first groups with presets.** `flow` and `viewports` in deep_flow, low_flow and hd_trio, which today have
   files of their own: their part files become their presets, so the first presets appear with B1's conversion.

## B. One settings file

1. **The settings file is the whole tree.** The header holds a file per part (setup, flow, viewports), each with its
   own files, default and unsaved state, so the menu has a submenu per part and a look is saved in three places.
   `SettingsStore` keeps one file per name for the whole root: `<app>/data/settings/<name>.json`, `.default.json`
   naming the one default; `load`, `save` and `load_default_files` drop their part, and `files=True`, `parts`,
   `tabs` and the setup-children rule of `validate_tree` go. The panel holds one `SettingsFile` for the root;
   `marks.Marks` and the page's tab marks drop their file per tab ("while its part's file has no file loaded"), so a
   tab is marked by its paths alone; `file_button` is the menu of A2 without parts. The word "part" leaves the code:
   `PartActions`, `SettingsFile.part`, `SettingsStore.parts`, the `part` argument of `SettingsLink.load`/`save` and
   of `server.py`'s handler, and the docstrings that name it. Callers: every app's `main.py`, `panel.process`,
   `panel.server`, `apps/smile/save/record.py` and `apps/smile/comfy/smoke.py` (`store.path('setup', …)`,
   `store.load(…, 'setup', …)`). A script (`scripts/settings_files.py`) converts each app's files once, in the same
   commit: the default setup file takes each part's current default file, so every app starts as it does now; every
   other setup file takes the part file of its own name, else the part's default; every flow and viewports file
   also becomes a preset of its class (`FlowSettings`, `ViewportsSettings`);
   `.default.json` names the setup's default; the part folders go (deep_flow, low_flow, hd_trio, white_space,
   smile).
2. **The viewports go back into the render tab.** They were moved out of the render to a tab of their own
   (41d12a6a8) only so they could have files apart; with presets that reason is gone. `viewports` moves from the
   setup to `render.viewports` (`Group(ViewportsSettings, presets=True)`) in deep_flow, low_flow and hd_trio; each
   app's `main.py` hands the render `setup.render.viewports`; the script moves the key in every settings file. Tab
   order: deep_flow and low_flow lose the viewports tab; hd_trio's becomes camera, perception, pose, flow, sequencer,
   render, panel, inout (its order from 7bc8d904 without viewports). Within render the viewports group sits after
   the render's own fields and groups, checked against panels.md. A monitor's change then marks the settings file
   unsaved, and loading a settings file sets the screens, as before 41d12a6a8.

## C. Words, documents and tests

1. **The glossary names the preset.** "The setup's or a tab's named file: settings file; not preset" becomes "The
   app's named file of the whole tree: settings file", and a new line: "A group's named values, loaded into any
   group of its class: preset" (his word: the textbook name).
2. **Documents and tests follow.** SETTINGS.md (Groups and sharing, The store; a preset's `INIT` values apply at
   startup only, and a preset of an older shape loads what it holds, the rest of the group kept), PANEL.md (Settings
   files, The tabs), RENDER.md (Viewports: `render.viewports`, its presets, no files of its own); tests: settings
   `test_store` with the preset store, panel `test_settings_file`, `test_link`, `test_tabs`, `test_marks`, test_page
   (a preset icon and its menu), each app's `test_settings_files` loading its converted files.

Checks: settings, panel and render tests, every app's tests, pyright; his eye.

Rules:
- glossary.md: the "settings file" line changes and "preset" gets one (C1).
- "Prefer not to change what `initialize()`, `update_from_dict()` and `to_dict()` do": unchanged; a preset uses them.
- "Keep settings files in sync with code changes": B1 and B2 convert every app's files in the same commit.
- "A script sits in a `scripts/` folder": the conversion is the repo's `scripts/`.
- "Code writes a user's setting only to follow the user's own act": a preset load is the user's pick.
- "An action is red when it stops or loses something, else white" (panel-look.md, 064d4b76): A2's white Save.
- panels.md "A panel holds the settings of its classes, a group each, in the order of its pipeline": the viewports'
  place in the render tab (B2).
