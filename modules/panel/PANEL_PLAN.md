# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

Order: A1, then A2. The layout is checked in the flow apps (deep_flow, low_flow); the other apps only keep starting and running, their look comes with their own app refactor.

## A. The panel on the PC and a phone

1. **A1 Groups, grid, advanced fields and phone layout.** Problem, measured (deep_flow `-sim` at 1280 and 375, screenshots in `F:\_scratch\panel_scan\deep_flow\`): four text sizes (group title 12 below label and value 14, tab 16, title 24); gaps of 16 between fields and 40 at a block break; 3 sliders of 190 px per row in the 736 px body with 134 px unused, slider labels cut at 112 px; every nested box the tab's `#181818`; at 375 the header covers 36% of the screen and 3 of 6 tabs show; 158 of Flow's 330 tap targets are under 32 px; the tab row's advanced toggle hides fields far from where they sit, and nothing shows a group has any.
   - Groups: every group folds and starts folded; its fold is remembered per app between runs (`.ui_state.json`, as today). Depth counts from the nearest container, a tab or a viewport row (seen in code: a viewport row is a card, `page._layer_card`, its monitor's groups its children). Depth decides only the look: a tab's own groups are group boxes (edge, title in the top line), deeper groups are sections (a small title with a fold arrow, no box and no fill). A box is a step lighter than what it sits on, as in Primer: tab body `#181818`, group box `#1d1d1d` with its `#3a3a3a` edge, the viewport lists with it; the palette's variables are named by role (`--poser-tab`, `--poser-group`; today the tab body is `--poser-card`), so the swap is made there. A group that holds groups gets its expand/collapse-all again; the tab's reaches every level.
   - Grid: columns of one width that follow the width by themselves (`repeat(auto-fill, minmax(174px, 1fr))`: 4 at 768, 2 in a viewport row, 1 at 375). A widget fills one column (slider, number, select, toggle, knob, color) or the full row (list, layer list, timeline, vector, rect); the fixed widths in `controls.py` (`w-48`, `w-16`, `w-24`, `w-36`, `w-72`) go, and a `width` hint (5 fields) becomes a column span. A block is an element of its own: a wrapping row of its label and fields, each one column wide, so a field hidden by a toggle or the advanced line drops out and the block shrinks; blocks share a line when they fit, a block that does not fit moves whole to the next, one longer than the row wraps inside. The width alone decides, no forced breaks. A field too wide for its column is cut off with a tooltip. This departs from Blender's and Unreal's one property per line to save vertical space.
   - The pinned bar keeps its one row, its controls one column wide.
   - Advanced fields: a group with advanced fields of its own ends in a line "Advanced (n)" that shows or hides them in place, each at its own spot in its own block; its sub-groups have their own line; its state is remembered as a fold is. A group without them shows no line. The tab row's advanced toggle goes. The 3D monitor's `orbit` fields lose the mark: their own folded group already hides them, and a group of only advanced fields would vanish with its line under the `:has()` rule.
   - One system for every field, in the shared CSS, nothing per field (proposed from the scan, his word pending): type scale 14 (group title, medium weight), 13 (label and value), 11 (caption); spacing step 8 (8 between rows and inside a box, 16 between groups; the block break 16).
   - Phone: one breakpoint at 600 px; below it tap targets are at least 32 px, a tap on a field's name shows its description, and the page keeps clear of the notch and home bar. The tabs keep their scroll arrows.
   - Docs: PANEL.md (the tabs, groups, grid, advanced line), SETTINGS.md (advanced), MONITOR.md (orbit). Tests: panel tests that a group with advanced fields has its line and one without has none; settings, guard tests; deep_flow and low_flow `test_settings_files`.
   - Check: the deep_flow `-sim` scan again on the user's go, compared with the screenshots above; every other app starts and stops.

2. **A2 A block carries no text.** Problem, seen in code: `block="X"` (36 in the apps, from `row_label`) puts screen text into the settings, the interface detail the hints try to keep out; a box title names the group and each field's label names the field.
   - `block` becomes `block: bool` on a block's first field; every `block="X"` and `block=""` becomes `block=True`, in every app and module, the mirror, the panel and SETTINGS.md; the panel draws no block name. A field that reads unclear without it gets a better label from the settings thread.
   - Tests: settings and panel tests, a count that every block is kept; every app's `test_settings_files`, guard tests, pyright.

Rules it touches:
- CLAUDE.md Naming, one term everywhere: "group box", "section" (A1).
- `.claude/rules/glossary.md`: "group box", "section" (A1).
- CLAUDE.md Packages, code that does the same is written once: one grid, one group look per depth (A1).
