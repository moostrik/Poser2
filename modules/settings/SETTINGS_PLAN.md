# Settings plan

## A. Files by tab, not by root group

A tab declared `Group(..., files=True)` has its own settings files (SETTINGS.md, The store); the header still has a
row of file controls for each part, the setup and each tab with files.

Steps:

- A2 The file controls go in the tab bar. Problem: the header has a row of file controls for each part, apart from
  the settings each one saves. The header keeps the setup's row. The tab bar's row of the active tab
  (`TabBar`: the hide toggles left, expand/collapse-all right) holds, in its middle, `file_controls(link, store, tab)`
  of the selected tab when it has files, in a compact size (dense, `size=sm`, a narrower dropdown); for another tab
  the middle stays empty. One `file_controls` with a compact option, not a second control. Docs: PANEL.md,
  SETTINGS.md. Tests: `modules/panel/tests/test_link.py`, `test_package.py`; the look is checked by the user in the
  app.

Rules touched:
- CLAUDE.md Packages, code that does the same is written once: A2 (one `file_controls` for the setup and the tabs)
