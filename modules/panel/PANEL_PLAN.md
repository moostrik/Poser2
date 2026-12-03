# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

Order: A first, then B on A's numbers.

## A. The scan

1. **A1 Screenshots and numbers, before the layout is built.** Problem: sizes and spacing feel off (group titles too small, widget text too big, too much vertical space), and the panel has never been seen on a phone.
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
   - Output: the screenshots in `/mnt/project-files/panel/scan/`, the reference for B's check; the numbers B needs (type scale, spacing step, column width, max width, breakpoint). No code changes.

## B. The layout, on the PC and a phone

1. **B1 Groups, grid and phone layout.** Built on A1's numbers.
   - Groups: every group folds and starts folded; its fold is remembered per app between runs (`.ui_state.json`, as today). Depth counts from the nearest container, a tab or a viewport row (seen in code: a viewport row is a card, `page._layer_card`, its monitor's groups its children). Depth decides only the look: a tab's own groups are group boxes (edge, title in the top line), deeper groups are sections (a small title with a fold arrow, no box and no fill). A box is a step lighter than what it sits on, as in Primer: tab body `#181818`, group box `#1d1d1d` with its `#3a3a3a` edge, the viewport lists with it; the palette's variables are named by role (`--poser-tab`, `--poser-group`; today the tab body is `--poser-card`), so the swap is made there (today every nested box is the same `#181818`, darker than the tab, so sub-groups read as one black hole). A group that holds groups gets its expand/collapse-all again; the tab's reaches every level.
   - Grid: fields lie on a column grid per group; a widget takes one column (slider, number, select, toggle) or the full row (list, layer list, timeline, vector, rect); a `width` hint (5 fields) becomes a column span. A block spans as many columns as it has fields (`grid-column: span N`); blocks share a line when they fit, a block that does not fit the rest of the line moves whole to the next, only a block longer than all columns wraps inside; its label takes one column. The width alone decides, no forced breaks; where a block with no label today only forced a break, fields may move up beside the previous block. A field too wide for its column is cut off with a tooltip. This departs from Blender's and Unreal's one property per line to save vertical space.
   - Phone: one breakpoint (about 600 px); below it the tab's file controls get their own line, controls take the full width, tap targets are at least 32 px, a tap on a field's name shows its description, and the page keeps clear of the notch and home bar.
   - Type scale, spacing step, column width, max width: from A1.
   - Check: A1's runs again on the user's go, their screenshots compared with A1's; panel, settings and guard tests.

Rules it touches:
- CLAUDE.md Naming, one term everywhere: "group box" and "section" (B1).
- CLAUDE.md Packages, code that does the same is written once: one grid, one group look per depth (B1).
