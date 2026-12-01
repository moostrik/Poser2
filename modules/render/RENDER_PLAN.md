# Render plan

What is left to do in `modules/render`.

These stay as they are, on the user's word:

- The similarity silhouette's thresholds stay in `SimilaritySilhouetteLayer`.
- The 2D and 3D flow layers stay separate until the flow is finished: their code is not shared and their files are not regrouped.
- `CropLayer` stays in `modules/render/modules/perception`, because it cuts the image to the pose model's crop.

The pixel buffer and fence code of `general/screen_recording` is not in this plan: `gl.PixelBufferPool` holds it, and `ScreenCapture` and `ScreenPreview` use it (GL plan D1, built in d1be9840). The pack and unpack alignment constants and their set-back in those two files go in GL's alignment item, where every transfer sets its own alignment.

## A. Monitoring: viewers, and each stage's monitors

The viewers and each stage's two monitors are built in deep_flow and low_flow ([RENDER.md](RENDER.md#viewers)); the check is left. What a stage computes stays in its settings; how a monitor draws is the monitor's.

1. **A5 Check.** In both apps, by his eye: three viewers, two textures of one stage over each other, a former stage over a latter by `z`, viewer 0 alone as the output; the render's GPU time with monitors off the same as before.

2. **A7 The show is one switch, under every monitor.** Today the fluid's `show` is a monitor like the others: a viewer switch per viewer and a `z`, so the panel has two buttons and none says show, and a monitor with a lower `z` can end up under it. And "the show" also names viewer 0 alone filling the window (`_draw_show`), a second meaning. Fix: `flow.fluid.show` becomes one switch, `show`; on, the fluid's picture is drawn in viewer 0, the output, at z -1, under every monitor. A monitor's `z` starts at 0 (min 0). The show stays a monitor, its `z` fixed at -1, in viewer 0 only. Viewer 0 alone filling the window is "the output": `_draw_show` becomes `_draw_output`, `_hold_show` `_hold_output`, and the docstrings that call the output "the show" follow. Both apps, their settings files and RENDER.md move with it.

3. **A8 The frozen board.** Today `HeldBoard` in `modules/board` holds the render's reads while `freeze_frame` is on. Its name is a second word for freeze (`set_held`), and it sits in `modules/board`, whose files each hold a slice, though it is the render's own reader of the board: `main.py` already writes to the real `RenderBoard`, and only the renders make and read it. Fix: rename it `FrozenBoard` with `set_frozen` and move it to `modules/render`; its write methods stay, since the board protocols hold reads and writes together; the renders type it as the render's reader, not as the board. Its test moves with it.

4. **A9 Viewers set from one place.** Today `num_viewers` is fixed at start (1 to 8), a monitor has a switch per viewer, its `z` is typed by hand so a monitor switched on can land under others, and the switches are spread over every stage's panel with no place that shows what a viewer holds. Fix:
   - The render root's `num_viewers` is a dropdown of 1 to 4 and changes live.
   - A monitor has `enabled`, a `viewer` dropdown of all four viewers and `z`, in place of its viewer switches: a monitor is in one viewer. A viewer above `num_viewers` is not drawn, so its monitors are neither updated nor drawn and keep their setting.
   - Switching a monitor on, or moving it to another viewer, puts it on top of that viewer's stack (one above its highest `z`), seen by the viewers comparing with the last tick (no bind); `z` can be changed from there and is saved.
   - The render root gets a viewer panel: per viewer its switch (the viewers' `enabled`, its panel in the main window) and its monitors, top to bottom, each with its `enabled` and `z`. These are the monitors' own fields shown in a second place, through a new panel control, not copies.
   - Viewer 0 keeps the `show` switch (A7) under everything.
   The perception monitor (`setup.render.perception`) moves with it. Both apps, their settings files, the panel control's test, RENDER.md and PANEL.md move with it.

A viewer in a window of its own (after the GL window probe of what an extra window costs) comes after A, on the same `viewers`. 

Rules it touches:

- panels.md: settings mirror the code; a monitor shows the structure.
- Keep presets and settings schemas in sync with code changes.
- Name a concept after what it is in the domain: viewer, monitor.
- Settings connect the user and a component, not two components: the viewer panel shows the monitors' own fields.
- Remove obsolete pathways instead of leaving parallel legacy ones: the playlists and main/debug pairs go, CROP mode and the view's pose too.
- Pose pipeline owns pose-derived values: the monitor draws, the view does not place the pose.
- A layer more than one app uses sits in `shared/`: the one `PoseMonitorCompositor`.
- Prefer to redraw a layer only when what it draws has changed.
- Name a concept after what it is in the domain, one word for it everywhere: freeze (`FrozenBoard`), the show, the output.
- board.md, each file holds one slice: the frozen board leaves `modules/board`.
- board.md, app code type-hints the concrete `RenderBoard`: the frozen board is the render's reader, typed as such.
- Glossary, an on/off switch is `enabled`: the show's switch is `show`, on the user's word.
