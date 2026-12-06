# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. READWRITE goes

`Field.READWRITE` is deprecated (SETTINGS.md, Access); only hd_trio's fields still declare it (its plan, topic C).

A1. With no field left on it, `Access.READWRITE` goes: `Field.READWRITE`, the warning in `BaseSettings.initialize()`,
the panel's handling (`page.py` inputs, `controls.py` class) and their tests (`test_access`, `test_controls`), and its
paragraph in SETTINGS.md. It comes after hd_trio's topic C.

## B. The header and the actions

The header line acts on the app (stop, the setup's file, the log, the address), the panel's toolbar on a tab, but
both follow the rules for settings controls (panel-look.md), so the off button lost its red and a dialog's Save looks
like Cancel. The header takes a 32 px title line for four icons, the off icon sits among the others, and the title is
a setting (`PanelSettings.title`) that four apps leave at "POSER".

B1. An action takes one of three colors: green for a dialog's main action (Save, Load), red for one that stops or loses
something (Stop, Delete, Discard, the off icon), white for the rest (Cancel). An action button is an edge with its text
in that color and no fill, the panel's button in the action's color. The palette gains Primer's green and red;
`confirm` and `dialog_button` take the color.

B2. The header is one row at the row height: the file button at the left, where an app's File menu sits; the app's
name centered, at the row's text size; at the right the log and the address, then a wider gap with a thin divider,
then the off icon at the far right. The address icon is `qr_code`, not `lan`: its menu lists the PC's local
addresses, the chosen one on top with its QR code, so a phone opens the panel by its camera (a browser's share needs
https, which the panel has not); a pick on another makes
it the chosen one, kept in the panel's state file (`.ui_state.json`, `PanelState`); a kept address no longer among
the PC's at start gives way to the first choice again. The first choice is the address the PC sends from by default (a
UDP socket connected to an outside address, which sends nothing, read by `getsockname`), else the first listed. Only
private addresses are listed (`ipaddress`'s `is_private`); the panel binds all interfaces (NiceGUI's `0.0.0.0`)
**(seen)**, and the QR never shows a public one. The code is smile's `qr_image` (`apps/smile/credit.py`, OpenCV's `QRCodeEncoder`),
which moves with `quiet_px` to `modules/utils`, written once: smile imports it from there, and the panel encodes it as
a PNG. The four header icons come from one set, Material Icons Outlined, at one size: `o_folder` (today
`folder_open`), `o_terminal`, `o_qr_code`, `o_power_settings_new`; all four glyphs are 18 of 24 units high, and the
outline keeps the terminal from reading as a larger filled box. The file button has no dot: its icon is amber (Primer's attention, `#d29922`) while any part's
values differ from its file, white when none do.

B3. The app's name is the app's: each app hands its name, written as the panel writes every name, to `PanelServer`
("Deep Flow", "HD Trio", "Low Flow", "Smile", "White Space"; written out, as `generate_label` would give "Hd Trio"),
and the header shows it; no text in the panel is in capitals; `PanelSettings.title` goes, and every app's settings
files drop its key, as does smile's `main.py` its line `settings.setup.panel.title = 'SMILE'`.

B4. A tab's toolbar joins the tab row, at its right, so the actions on a tab sit next to the tabs: the init toggle,
then expand/collapse-all. The init toggle keeps its icon, `construction`. The tabs' labels lose Quasar's capitals
(`no-caps`): "Flow", not "FLOW", as every other name in the panel.

B5. The flow apps have a second part with files, `flow` (SETTINGS.md, The store), and its file button shows only
while its tab is open, a second folder icon beside the setup's. The header's file button holds every part, as a File
menu does, with one level of submenu at most: its menu has a row per part, the setup first, naming the part and its
loaded file ("Setup · studio ▸"), amber while the part's values differ from the file; each opens the part's menu. An
app with only the setup opens the setup's menu at once; in an app with more parts the menu opens with the submenu of
the part used last already open, kept in the panel's state file (`.ui_state.json`, `PanelState`) with the fold
state.

A part's menu keeps files and commands apart, in a File menu's order, opening before saving: first a grey "Files"
heading over the part's files, with the check on the loaded one: a pick on a name loads it, and a small delete icon at
the row's right, red (B1), deletes that file after "Delete …?", so a file is deleted where it is listed, without
loading it first (`SettingsFile.delete(name)`; deleting the loaded file leaves none loaded, so Save opens Save as);
the default file's row has no delete icon, so a part always has its default; a divider; Save, Save as… and Revert, each with its icon; a divider; Set as default, the panel's own
command, last. The menu has no Delete… command and no deeper level. The default file's name, in a part's row and in
its Files list, carries a small outlined star (`star_outline`) at its upper right, in the color of the name (grey, or
amber while unsaved), in place of today's filled star column. The tab's file button goes. The parts stay independent
files; only the button is one.

B6. The file a part starts on is its "default file", the textbook name for a marked item with a Set as default
command. Today it is the "startup" file, and a new version of it takes a Save as and then a Set as startup. The Save
as dialog gains a "Set as default" checkbox under the name, ticked when the part's loaded file is the default one, so
a new version of the default file becomes the default in the same step. The word changes everywhere at once
(`modules/settings/store.py`, its callers in the panel, the apps' `main.py`, the tests, PANEL.md and SETTINGS.md):

- `STARTUP_FILE`, `.startup.json` → `DEFAULT_FILE`, `.default.json`; the file is gitignored, one per machine, so each
  machine's is renamed at its update (this PC's at the build)
- `SettingsStore.startup()` → `default()`, `set_startup()` → `set_default()`, `load_startup()` →
  `load_default_files()` (not `load_defaults`, which reads as the fields' defaults)
- `default_startup`, the name a part starts on when the file names none (`studio`) → `fallback_name`, so it does not
  meet the default file; the panel's config key `"default_startup"` (`server.py`, `process.py`) alike
- the panel's "Set as startup" → "Set as default"; `settings_file.py`'s and `file_button.py`'s startup names alike
- `scripts/trial_runs.py` (`POINTER`, `DEFAULT_STARTUP`), `scripts/model_benchmark.py` (`DEFAULT_STARTUP`),
  `scripts/white_space_probe.py` (its `load_startup` patch)

## Checks

| Step  | Check |
|-------|-------|
| each  | the panel's and the settings' tests, the guard tests, pyright |
| B2    | smile's `test_credit` after `qr_image` moves |
| B5    | `test_settings_file`: `delete(name)`, the default file's row without delete |
| B6    | `test_store` and `test_settings_file` for the new names and `save_as(name, default)` |
| B1–B6 | Matthias opens the panel |

## The rules it touches

- Remove obsolete pathways instead of leaving parallel legacy ones: A1, B3
- Settings connect the user and a component, not two components: B3
- Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change: B6
- panel-look.md, "A small icon is a bare white Material icon" and "Status colors mark only a status": B1 adds "An
  action's edge and text are green for a dialog's main action, red for one that stops or loses something, else white;
  an icon that stops or loses something is red, the file icon amber while unsaved" (on his word)
