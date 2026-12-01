# Render plan

What is left to do in `modules/render`.

These stay as they are, on the user's word:

- The similarity silhouette's thresholds stay in `SimilaritySilhouetteLayer`.
- The 2D and 3D flow layers stay separate until the flow is finished: their code is not shared and their files are not regrouped.
- `CropLayer` stays in `modules/inference`, because it cuts the image to an inference crop.

The pixel buffer and fence code of `general/screen_recording` is not in this plan: `gl.PixelBufferPool` holds it, and `ScreenCapture` and `ScreenPreview` use it (GL plan D1, built in d1be9840). The pack and unpack alignment constants and their set-back in those two files go in GL's alignment item, where every transfer sets its own alignment.

## A. Monitoring: viewers, and each stage's monitors

The flow apps (deep_flow, low_flow) pick what a panel shows in two places: the playlists `layer.main` and `layer.debug` at the top of the render panel, and each stage's `monitor_main` and `monitor_debug`. There are two panels only, a stage shows one texture per panel, and the order is the playlist's. The textbook split (compositors: Nuke's viewers, TouchDesigner's display flag): a **viewer** is where you look; a stage's **monitor** says how it is drawn and which viewers it is in. What a stage computes stays in its settings; how a monitor draws is the monitor's.

1. **A1 Viewers.** There are two panels only, chosen by two playlists and a `render.debug` switch. The render's `viewers` group: `num_viewers` (fixed at start, default 2) viewers side by side in the window, each with `enabled`, as today's main and debug panels; a viewer takes the shape of the lowest monitor in its stack. Viewer 0 is the output, the panel the screen recording records; with viewer 0 the only one on, it fills the window as the show does today (no borders, the show's blend), so `render.debug` goes. `layer.main`, `layer.debug`, `Layers` and `SHOWN` (chain.py) go.
2. **A2 A stage's monitors.** A stage shows one texture per panel, chosen in two places. Every stage that can be shown (input, view, color, motion, bridge, fluid, the pose) has two monitors, `monitor_0` and `monitor_1`: more than two layers of one stage is seldom wanted and quickly a mess. A monitor holds `viewers` (a list of switches, one per viewer, its length `num_viewers`), `z` (an integer, default 0) and its look: a flow stage's today's `Monitor2DLayerSettings` / `Monitor3DLayerSettings` (texture, view, advanced); the input and the pose their own settings as now. A layer without a look, the fluid's picture `show` and the time series, has only `viewers` and `z`. `monitor_main`, `monitor_debug`, `MAIN_TINT` and `DEBUG_TINT` go.
3. **A3 Drawing.** The order is set in a playlist apart from the stages. A viewer draws every monitor whose switch for it is on, by `z`, then the chain's order, then the monitor's number; so two textures of one stage overlap, and a former stage goes over a latter by its `z`. A monitor in no viewer is neither updated nor drawn.
4. **A4 Presets.** The presets hold the playlists and main/debug pairs. Both apps' presets move: `layer.main` and each `monitor_main` become `monitor_0` in viewer 0, `layer.debug` and `monitor_debug` become `monitor_1` in viewer 1, `render.debug` off becomes viewer 1 off, a playlist order that differs from the chain's becomes `z`; values kept.
5. **A5 Check.** Unit tests for the order (z, chain, number) and the preset move; then in both apps, by his eye: three viewers, two textures of one stage over each other, a former stage over a latter by `z`, viewer 0 alone as the show; the render's GPU time with monitors off the same as before.

A viewer in a window of its own (after the GL window probe of what an extra window costs) comes after A, on the same `viewers`. The input stage's monitor (its main and debug, CAMERA_PLAN A2) moves with A4.

Questions:

- `show`'s new name is not chosen yet; A uses whatever name it has when built.

Rules it touches:

- panels.md: settings mirror the code; a monitor shows the structure.
- Keep presets and settings schemas in sync with code changes.
- Name a concept after what it is in the domain: viewer, monitor.
- Remove obsolete pathways instead of leaving parallel legacy ones: the playlists and main/debug pairs go.
