# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. The viewport and layer rows

1. **Layers are added by dragging only.** A kind is added two ways today: a chip dragged into a list, and the add
   icon's menu in each viewport's title and on the new-viewport row (`LayerList._title`, `_pick`). Dragging works on
   the phone too, so the menu is a second way. The add icon, its menu and `_pick` go, with `.poser-list-add`; the
   new-viewport row keeps "New viewport · drag new layer here". The new list's rows then need not leave its add icon
   clickable (`poser-chip-held`). PANEL.md's layer list section follows.
2. **A viewport's title: name, eye, x.** A viewport cannot be removed today except layer by layer. A red `close`
   icon after the eye removes the viewport's layers and their settings, so the viewport goes as an emptied list does
   (`LayerLists.changed`). As it loses settings it asks first, as the layer reset does: "Remove <viewport> and its
   layers?". The first viewport, which always shows, has no x. It is red as a loss (panel-look).
3. **A layer's row: name, eye, tune, x.** A layer cannot be hidden today without losing its settings, and its row ends
   in a grip. The `SettingsList` keeps an `enabled` per child beside its kind, written in the file's item
   (`{id, kind, enabled, ...}`), on when a file has none; the eye flips it. The render's `Viewports` draws only an
   enabled layer and keeps the hidden one's settings. The grip goes from the layer rows: the whole row is the drag
   handle, a drag starting only on movement, so a click on an icon still works. The other sortable lists keep their
   grip. SETTINGS.md, RENDER.md and PANEL.md follow.
4. **One order for a row's icons.** The eye comes first and the x last, at the row's right edge, in both rows above.
5. **No line, no row edge.** The viewport's title has a line from its name to its icons, which it does not need, and
   each layer row has a 1 px `--poser-field-border` (#555) edge, lighter than the viewport box's `--poser-field-edge`
   (#3d444d), so it reads as a bright outline inside the box. The line goes (`ui.space()` again, `.poser-list-line`
   with it) and the rows lose their edge; they keep the darker fill (`--poser-page-field`) and the 2 px gap, so each
   layer still reads as a box of its own. PANEL.md follows.

Checks: panel, settings and render tests, the three apps' tests, pyright; his eye, also on the phone.

Rules:
- "Prefer not to change what `initialize()`, `update_from_dict()` and `to_dict()` do" (CLAUDE.md): A3 adds `enabled`
  to a list item; old files read as on.
- "Green, amber and red mark a status or an action…": A2.
- "Hue marks what is on…": A3, the layer's eye.
- A new line in `.claude/rules/panel-look.md`, "In a row, the eye is the first icon and the remove the last": A4.
