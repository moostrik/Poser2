# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. Sizes that follow the content, chips like layers

1. **The settings overlay fits its viewport.** A layer's `tune` overlay (`page.overlay`) is a Quasar menu teleported to
   the page body, 560 px wide up to 90 % of the window (panel.css `.poser-overlay`) and up to 65 % of the window high
   (Quasar's `.q-menu`), so it is taller than the viewport box and wider than the panel column. The menu is built
   inside the 20 px `tune` icon, so the icon is its anchor and Quasar's `fit` alone would make it only as wide as the
   icon. Its menu targets the layer row (Quasar's `target`) with `fit` and the list's box width as its max width, so
   it opens under its row, as wide as its viewport list, its height capped with a scroll, and kept inside the window,
   which Quasar already does.
2. **No space under a tab.** Every tab ends in 320 px of nothing (`padding-bottom: 320px` on the tab panels,
   `TabBar.panels_for`). It came in with the log in NiceGUI (35b7a9596, 2026-04-04), so the end of a tab could scroll
   up above the log drawer (inferred; the commit names no reason). The fixed padding goes; while the drawer is open the
   page's foot leaves room as high as the drawer is, so a tab ends where its content does when the drawer is closed.
   The drawer is a `position: fixed` div (`log_drawer`), not a Quasar footer, so nothing else leaves room for it: the
   room is set where the drawer opens, closes and is dragged (the log toggle, `panel.dragHandle`).
3. **A layer list as high as its rows.** `ListBox.pad` rounds a list up to whole 48 px grid rows (`whole_rows`), which
   leaves 8, 24 or 40 px under the last layer by its count, and `.poser-block > .poser-layer-list` stretches each list
   to the tallest on its line (c3a58ccd6). Both go for the layer lists, so each ends under its last row with the
   list's 8 px padding; the other lists (`SortableList`, `Checklist`, `Playlist`) keep `pad`. The browser test that
   holds every field to whole rows (`test_every_widget_is_a_row_or_whole_rows_high`) leaves out `.poser-layer-list`.
4. **Chips look like layers.** The kind chips outside the viewports still end in a grip and have another shape and
   color than the layer rows. A chip becomes the same box as a layer row (height, fill, edge, text color), without a
   grip; it drags whole already (`chip_row.js` has no handle).
5. **Layers and chips have an edge.** A layer row is dark fill on the dark list, with no edge. Rows and chips get a
   1 px edge in `--poser-field-edge` (#3d444d), the viewport box's own edge, so each reads as a box without a bright
   outline.
6. **Layers and chips are pitch black.** A layer row is #030303 and a chip the list's tinted fill, so they differ.
   Both take #000 (his word). **A viewport's x is white.** It is red today and asks first, unlike a layer's x;
   removing a viewport is not destructive enough for that (his word), so it is white like a layer's x and removes
   the viewport at once.
7. **The new-viewport row is plain.** It shows an eye though it has no layers, and its dashed edge is #555, brighter
   than every other edge. The eye goes from that row and its dashed edge takes `--poser-field-edge` (#3d444d); it
   reads "New viewport · drag a layer here".
8. **Even padding in and around the layers.** A viewport box is padded 0 10 8 6 px (left 6, right 10) and a layer
   row 0 0 0 4 px, with 2 px above and below each row, so the rows sit off-center and their icons touch the right edge.
   The layer list's box (`.poser-layer-list > .poser-list`, the other lists unchanged) gets 8 px on every side under
   its title, rows 2 px apart; a row and a chip get 8 px left and 4 px right, so text and icons sit evenly inside the
   edge. The title row's icons are 4 px apart today (`.poser-list-title`) and take 6 px. The x sits 12 px from the eye (the other icons 6 px apart), in
   the viewport title and the layer row, so a tap on the eye does not hit the x (his word).
9. **Viewport 0 can be removed.** The first viewport has no x today, though he decided long ago that a viewport is
   numbered by its place and there may be none. Every viewport gets the x. The viewports are four fixed groups
   (`viewport_0`..`viewport_3`); removing one moves each later viewport's layers and `enabled` one group down, so
   viewport 1 becomes viewport 0; with none left the tab shows only the new-viewport row. The output and recording follow
   viewport 0 as today, so they draw whatever is first, and nothing when there is none. `LayerLists` makes the
   shift: on a remove it moves each later list's children (with their ids, settings and `enabled`) and its owner's
   `enabled` one list down; `changed` shows the first list only when it holds a child, and every list gets the x.
10. **An off eye is white.** An off eye (`o_visibility_off`) is grey #9198a1, which the panel uses for what cannot be
    changed now ("Dim is what cannot be changed now"), so it reads as unclickable. It is white like the other icons;
    the crossed shape says off, the hue says on.

Documents: PANEL.md's layer lists section follows each step; RENDER.md's viewports section says viewport 0 may be
empty (A9).

Checks: panel and render tests, pyright; his eye.

Rules:
- "A control taller than a row is a whole number of rows high" (panel-look.md): A3 breaks it for a layer list; the
  line changes in the same build to name the layer list as its exception.
