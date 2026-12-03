# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. The layout

1. **A1 A 12-column grid, whole sliders, two text levels.** Problem, seen in the app (his eye, 2026-12-03) and code (c874cd19b): every widget takes one whole column (174 to 218 px), so nothing snaps and toggles and buttons sit alone with empty space beside them; a slider's handle overhangs its cell and is cut off at both ends; group titles and field labels are the same white.
   - Each group's fields lie on a 12-column grid (Bootstrap's and Material's layout grid); a widget kind spans a fixed count: slider and select 4 (three a row), color 3, toggle, switch, number, knob and button 2, list, layer list, timeline, vector and rect 12; a `width` hint gives the span. A block keeps its fields together and moves whole to the next line when it does not fit. A box narrower than about 560 px (a phone, a viewport row) has 4 columns by a CSS container query: 4-spans take the row, 2-spans go two a row.
   - A slider's track sits half a handle in from each side, so the handle is whole at both ends.
   - Text: group and section titles `#e6edf3` semibold, field labels Primer's muted `#9198a1`, values `#e6edf3`.
   - Mockups: in the project files, `panel/grid_mockup_pc.png`, `panel/grid_mockup_phone.png`.
   - Docs: PANEL.md. Tests: panel tests for the span per widget kind. Check: the deep_flow `-sim` scan at 1280 and 375 on his go, screenshots to him before the commit; every other app starts and stops.

## B. The settings hints

1. **B1 A block carries no text.** Problem, seen in code: `block="X"` (from `row_label`) puts screen text into the settings, the interface detail the hints try to keep out; a box title names the group and each field's label names the field.
   - `block` becomes `block: bool` on a block's first field; every `block="X"` and `block=""` becomes `block=True`, in every app and module, the mirror, the panel and SETTINGS.md; the panel draws no block name. A field that reads unclear without it gets a better label from the settings thread.
   - Tests: settings and panel tests, a count that every block is kept; every app's `test_settings_files`, guard tests, pyright.

Rules it touches: none.
