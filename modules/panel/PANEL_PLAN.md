# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

Order: A1.

## A. The panel on the PC and a phone

1. **A1 A block carries no text.** Problem, seen in code: `block="X"` (36 in the apps, from `row_label`) puts screen text into the settings, the interface detail the hints try to keep out; a box title names the group and each field's label names the field.
   - `block` becomes `block: bool` on a block's first field; every `block="X"` and `block=""` becomes `block=True`, in every app and module, the mirror, the panel and SETTINGS.md; the panel draws no block name. A field that reads unclear without it gets a better label from the settings thread.
   - Tests: settings and panel tests, a count that every block is kept; every app's `test_settings_files`, guard tests, pyright.

Rules it touches:
- none
