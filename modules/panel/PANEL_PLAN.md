# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. The hue and the tab order

A1. The log drawer's drag handle takes the hue only while it is held. Today it turns the hue as soon as the pointer is over it (`.log-drag-handle:hover`, static/panel.css:414), so the hue marks a hover, which it marks nowhere else. Its `:active` also drops the hue during a drag, as soon as the pointer leaves the 6 px handle.
- Drop `:hover` and `:active` from the handle's rule, so it keeps its separator grey.
- `panel.dragHandle` (static/panel.js) puts `log-drag-handle-held` on the handle at its mousedown and takes it off at the mouseup on the document, as `.poser-row-held` and `.poser-digit-held` do; panel.css gives `.log-drag-handle-held` the hue.
- Checks: the panel tests, pyright, and his eye: no hue on hover, the hue for the whole drag.

A2. The Viewports tab sits before the render tab. It holds what the render draws, so it comes first in the order of use. In deep_flow, low_flow and hd_trio, `SetupSettings` declares `viewports` before `render` (apps/deep_flow/settings.py:273, apps/low_flow/settings.py:305, apps/hd_trio/settings.py:460).
- No settings file changes: a tab's file is its own (`files=True`), and the setup's file keys its groups by name.
- Checks: the three apps' settings-file tests, pyright, and his eye on the tab bar.

A3. A viewport's on/off is a bare eye icon after its add icon, at the title row's right end. Today `LayerList._title` (layer_list.py) builds a Quasar switch (`TitleSwitch`, controls.py) before the add icon; next to the row's bare 20 px icons it reads as a dim grey pill.
- `TitleSwitch` becomes a bare icon (`poser-icon`): `o_visibility` in the hue when on, `o_visibility_off` grey when off, as the row's other bare icons; a click flips the field, with `click.stop` so the list does not fold, and the field's description as its tooltip.
- `LayerList._title` builds the add icon first, then the eye.
- Between the name and the add icon a thin line in the field-border color (`--poser-field-border`) fills the space, in place of today's empty `ui.space()`; on the new-viewport row it is hidden, as the name is.
- Each layer row is a box of its own: a 1 px border in the field-border color (`--poser-field-border`), its rounded corner and a fill darker than the list's, the palette's darkest grey (`--poser-page-field`, #030303), so a layer and its viewport's box differ in darkness, with a small gap between rows; a held row keeps its held fill (`.poser-row-held`). Today the row (`.poser-list-row`, static/panel.css:249) has neither border nor fill, and only the list around the rows has an edge. The rule goes on `.poser-layer-row`, so the other lists' rows stay as they are.
- Checks: the panel tests, pyright, and his eye.

## The rules it touches

- Hue marks what is on, chosen or how much, and what you hold while you hold it (panel-look.md): A1, A3
- A small icon is a bare Material icon, no box (panel-look.md): A3
- A panel that is not one pipeline (an app's root, the render tab) may order its groups by use (panels.md): A2
