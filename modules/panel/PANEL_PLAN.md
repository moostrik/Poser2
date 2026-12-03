# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

Order: A first (the settings thread needs its hints), then B, then C on B's numbers.

## A. The settings hints

Nothing changes in how the panel looks; the settings thread's clean-up uses these hints.

1. **A1 One `block` hint in place of `newline` and `row_label`.** Problem, seen in code: what belongs together is said by two layout hints, `newline` (a full-width break) and `row_label` (a title before a field), about 170 and 50 uses.
   - A mechanical rename, no judgement about what belongs together (that is the settings thread's): `Field` takes `block: str | None` on a block's first field, its text the block's label (empty: none). `newline=True` becomes `block=""`, `row_label="X"` becomes `block="X"`, in every app and module, the mirror, the panel and SETTINGS.md; `newline` and `row_label` go. The panel draws a block as it draws them today.
   - Today's blocks are a starting point; the settings thread moves, names or removes them later.
   - Tests: settings and panel tests, with one that every former `newline` is now a `block` (none lost or added; seen in code: all 36 `row_label`s in the apps sit on a field with `newline=True`, so the mapping is one to one); every app's `test_settings_files`, guard tests, pyright.
   - Glossary: "block", the fields that belong together, from one `block` hint to the next.

2. **A2 The `advanced` mark, with the monitors as its first users.** Problem, seen in code: a rarely changed detail can only be hidden by making a group (the monitors' `advanced` group, `Monitor2DLayerSettings` in `modules/render/modules/flow` and the 3D monitor built on it); and the tab row hides by kind with one class per combination of the three kinds (`ACCESS_CLASS`, 7 classes), 15 with a fourth.
   - `Field` takes `advanced: bool`, a detail rarely changed; the mirror carries it.
   - The tab row gets a fourth toggle beside the three access toggles that shows or hides the advanced fields, remembered per tab. A box hides when it shows no field, by CSS `:has()`; `ACCESS_CLASS` goes.
   - The monitors' `advanced` group goes: its fields become the monitor's own, marked `advanced`. The 3D monitor's (`Monitor3DAdvancedSettings`, seen in code) holds a group `orbit` (yaw, pitch, zoom) and `slice_position`: `orbit` stays a group of the 3D monitor with its fields marked `advanced`, so the CSS rule hides it when they are hidden. Call sites reading `settings.advanced`: `monitor_2d_layer.py`, `monitor_3d_layer.py` (5 places), `modules/render/modules/flow/tests/test_monitor_mouse.py`. Settings files: the keys under `advanced` move up one level in `apps/deep_flow/data/settings/setup/settings.json` and `apps/low_flow/data/settings/setup/settings.json`, the only files holding monitors (seen in code). Other fields are marked by the settings thread later.
   - Docs: SETTINGS.md, PANEL.md. Tests: as A1, `test_monitor_mouse.py`, and both apps' `test_settings_files` (the moved keys load with no warning).

## B. The scan

1. **B1 Screenshots and numbers, before the layout is built.** Problem: sizes and spacing feel off (group titles too small, widget text too big, too much vertical space), and the panel has never been seen on a phone.
   - Runs, on the user's go, each stopped in a `finally`: deep_flow `-sim` (its default recording, `.venv`, about 10 minutes), white_space `-sim` (20261024-164009_ICK, `.venv-oakd`, about 10 minutes), and low_flow (`.venv`), hd_trio (`.venv-oakd`) and smile (20261121-194424_Oak Test_v2, `.venv`) about 3 minutes each. The panel at PC width (1280) and at 375 (the narrowest current iPhone).
   - Looked at, top to bottom:
     1. Header: title, log and connection buttons, file controls, exit; one line on the PC, how it wraps at 375; stays put while scrolling.
     2. Pinned bar: lights and latencies the same height, the pinned controls, readable at 375.
     3. Tab bar: do the tabs fit or scroll at 375; the active tab's row (hide toggles, file controls, expand/collapse-all), the same height on every tab, and whether it runs off at 375.
     4. Group boxes: folded and open, nested, titles readable, the fold arrow easy to hit, the nested boxes' colors.
     5. Fields: sliders, number boxes, selects, toggles, knobs, color fields, buttons; widths, anything cut off, fields too wide for a column, whether a knob (40 px dial and caption) and a color field fit one column; CSS `:has()` works on both screens.
     6. Render tab: the viewport lists (side by side on the PC, stacked at 375), their rows, arrows, add menu, an opened row with its groups; the window and recorder groups.
     7. Flow tab: the longest tab, fluid's many groups.
     8. Log drawer: buttons, level colors, the handle, how much of a phone it covers.
     9. Pop-ups: save as, delete, notifications, the menus, the shutdown overlay.
     10. Touch (at 375): tap target sizes, descriptions without hover, a slider or knob drag against page scrolling, opening a select.
     11. Scrolling: the top stays put, each tab keeps its scroll position.
   - Judged at every step: fits or runs off the edge; readable; reachable; the palette's colors; text against widget size; vertical space between rows, fields and boxes; horizontal alignment, widths relative to the group; the max width (768 px today).
   - Output: the screenshots in `/mnt/project-files/panel/scan/`, the reference for C's check; the numbers C needs (type scale, spacing step, column width, max width, breakpoint). No code changes.

## C. The layout, on the PC and a phone

1. **C1 Groups, grid and phone layout.** Built on B1's numbers.
   - Groups: every group folds and starts folded; its fold is remembered per app between runs (`.ui_state.json`, as today). Depth counts from the nearest container, a tab or a viewport row (seen in code: a viewport row is a card, `page._layer_card`, its monitor's groups its children). Depth decides only the look: a tab's own groups are group boxes (edge, title in the top line), deeper groups are sections (a small title with a fold arrow, no box and no fill). A box is a step lighter than what it sits on, as in Primer: tab body `#181818`, group box `#1d1d1d` with its `#3a3a3a` edge, the viewport lists with it; the palette's variables are named by role (`--poser-tab`, `--poser-group`; today the tab body is `--poser-card`), so the swap is made there (today every nested box is the same `#181818`, darker than the tab, so sub-groups read as one black hole). A group that holds groups gets its expand/collapse-all again; the tab's reaches every level.
   - Grid: fields lie on a column grid per group; a widget takes one column (slider, number, select, toggle) or the full row (list, layer list, timeline, vector, rect); a `width` hint (5 fields) becomes a column span. A block spans as many columns as it has fields (`grid-column: span N`); blocks share a line when they fit, a block that does not fit the rest of the line moves whole to the next, only a block longer than all columns wraps inside; its label takes one column. The width alone decides, no forced breaks; where a `newline` today only forced a break, fields may move up beside the previous block. A field too wide for its column is cut off with a tooltip. This departs from Blender's and Unreal's one property per line to save vertical space.
   - Phone: one breakpoint (about 600 px); below it the tab's file controls get their own line, controls take the full width, tap targets are at least 32 px, a tap on a field's name shows its description, and the page keeps clear of the notch and home bar.
   - Type scale, spacing step, column width, max width: from B1.
   - Check: B1's runs again on the user's go, their screenshots compared with B1's; panel, settings and guard tests.

Rules it touches:
- CLAUDE.md Naming, one term everywhere: `newline` and `row_label` become `block` (A1); "group box" and "section" (C1).
- `.claude/rules/glossary.md`: "block" (A1).
- CLAUDE.md API evolution, keep settings files in sync, update all call sites: A1, A2.
- CLAUDE.md Packages, code that does the same is written once: one grid, one group look per depth (C1).
