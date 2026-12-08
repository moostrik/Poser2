# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## B. Viewports

Today a chip drop takes a free slot (two a kind) and a used kind's chip dims. The layer list follows the textbook layer panel (OBS sources, Photoshop layers): a row holds the name and its icons, and all options sit behind one properties icon. Checks per step: the panel tests and pyright; he opens the panel.

B6. A viewport on or off. A viewport takes screen space in the main window when its list holds a layer, viewport 0 always (`Viewports.update`, `panels`), so switching one off means taking all its layers out, and viewport 0 cannot be switched off. Each viewport, viewport 0 included, becomes a group, the app's `ViewportSettings`: `enabled` (on by default) and `layers`, the list typed on the app's `Monitor`. `enabled` decides only the main window: `Viewports.update` gives space to each enabled viewport holding layers, viewport 0 when it is on. The output window and the screen recording read viewport 0's stack, not `panels` (each app's render `draw` for a window other than 0, and `_draw_screen_recording`), so viewport 0 off changes nothing the audience sees. `shown`, the monitors that run, keeps viewport 0's layers, which feed the output, and leaves out a monitor placed only in viewports 1–3 that are off, so it does no work. With every viewport off or empty the main window shows only its background, so the layouts take `panels` empty (deep_flow and low_flow `_make_layout`, low_flow's panel size from `get_allocation_size('panels', 0)`, hd_trio's `_layout_panels`). The panel shows each viewport group as its list, with the `enabled` switch at the right of the list title, viewport 0's too; an off viewport's rows look as normal, the switch alone shows it is off; an empty viewport is shown or hidden as today, whatever its switch. That is a small special case in page.py `body` and in `LayerLists`, which today take the lists as fields of one settings instance: a group of `enabled` and one layer list shows as that list. `Viewport.list_name` and `LayerLists` find the lists one level down (`viewport_1.layers`), and the viewports files follow. Checks: the render's viewport tests, the panel tests, the three apps' settings-file tests, pyright; he checks the main window with every viewport off or empty. Documents: RENDER.md#viewports, PANEL.md.

## The rules it touches

- A document describes what is built: B6
- Keep settings files in sync with code changes: B6
- An on/off switch: `enabled`; not `active` (glossary): B6
- Dim is what cannot be changed now: B6 (an off viewport's rows stay as normal)
