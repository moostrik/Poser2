# Render plan

What is left to do in `modules/render`.

These stay as they are, on the user's word:

- The similarity silhouette's thresholds stay in `SimilaritySilhouetteLayer`.
- The 2D and 3D flow layers stay separate until the flow is finished: their code is not shared and their files are not regrouped.
- `CropLayer` stays in `modules/inference`, because it cuts the image to an inference crop.

The pixel buffer and fence code of `general/screen_recording` is not in this plan: `gl.PixelBufferPool` holds it, and `ScreenCapture` and `ScreenPreview` use it (GL plan D1, built in d1be9840). The pack and unpack alignment constants and their set-back in those two files go in GL's alignment item, where every transfer sets its own alignment.

## A. Monitoring: viewers, and each stage's monitors

The flow apps (deep_flow, low_flow) pick what a panel shows in two places: the playlists `layer.main` and `layer.debug` at the top of the render panel, and each stage's `monitor_main` and `monitor_debug`. There are two panels only, a stage shows one texture per panel, and the order is the playlist's. The textbook split (compositors: Nuke's viewers, TouchDesigner's display flag): a **viewer** is where you look; a stage's **monitor** says how it is drawn and which viewers it is in. What a stage computes stays in its settings; how a monitor draws is the monitor's.

1. **A5 Check.** In both apps, by his eye: three viewers, two textures of one stage over each other, a former stage over a latter by `z`, viewer 0 alone as the show; the render's GPU time with monitors off the same as before.

A viewer in a window of its own (after the GL window probe of what an extra window costs) comes after A, on the same `viewers`. 

Questions:

- `show`'s new name is not chosen yet; A uses whatever name it has when built.

Rules it touches:

- panels.md: settings mirror the code; a monitor shows the structure.
- Keep presets and settings schemas in sync with code changes.
- Name a concept after what it is in the domain: viewer, monitor.
- Remove obsolete pathways instead of leaving parallel legacy ones: the playlists and main/debug pairs go.
