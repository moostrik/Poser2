# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. Normal boxes in the viewports tab

The look is the thread's mockup viewports_tab_mockup_v2.png, with chips and layers pitch black.

1. **A chip and a layer are one normal box.** A chip (`LayerLists.build_chips`, a plain div) and a layer row
   (`controls.LayerRow`) share one copied CSS rule (`.poser-layer-row, .poser-layer-chip`, panel.css:326) with sizes
   nothing else uses: 28 px high, 2 px apart, padding 0 4 0 8. The 4 px right suits a row ending in an icon, not a
   chip ending in text, so the chip's label sits off-center. `LayerRow` becomes the one part: the panel's normal box
   size (40 px, padding 0 10px, radius 4, 1 px `--poser-field-edge`), filled pitch black (`--poser-layer`, #000, his
   word), 8 px apart like every box; it drops `poser-list-row`. A chip is a `LayerRow` without icons. The chip row
   (`ChipRow`) takes `.poser-block` and each chip `--span: 2`, so chips sit on the 12-column grid.
2. **A viewport is a normal group box.** The viewport list is a box of its own (`.poser-list`, tab field fill,
   padding 0 8 8, 40 px title). `LayerList` is built on `controls.GroupBox` (not restyled to look like one), which
   gets a title hook as `ListBox` has (`title=`) for the eye and x and the new-viewport text; fold, state key and
   unsaved mark then come from `GroupBox`, and its title keeps a group's thin line between name and icons (his card). The new-viewport box is that group box with a dashed edge, one box high,
   reading "New viewport · drag a layer here"; its drop cover over the whole box (panel.css:302-311) carries over.
   The other lists (`SortableList`, `Checklist`, `Playlist`, `Order`) keep `ListBox`.
3. **The settings overlay holds only the settings.** Its title row has the layer's name, a red reset and a close x;
   the x sits right under the row's own remove x and confuses, and the name repeats the row above. The title row
   goes (name, reset, close); the tune icon toggles the menu (`menu.toggle`), and a tap outside or Escape closes it.
   It stays an overlay under its row, as wide as it (no foldout). The panel then cannot reset a layer (his word:
   no default button); removing it and dropping a new chip gives the defaults. `confirm` leaves page.py if unused.

Checks: panel tests, test_page included (rows and chips 40 px and 8 px apart, no overlay title row, the layer-list
gap test updated), the three apps' tests, pyright; his eye.

Documents: PANEL.md (layer lists, overlay).

Rules:
- "A control taller than a row is a whole number of rows high" (panel-look.md): the exception is reworded to "a
  layer list is as high as its layers, as a group box is".
- "A small icon is a bare Material icon, no box": the legend's eye and x.
