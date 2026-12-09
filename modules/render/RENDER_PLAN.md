# Render plan

What is left to do in `modules/render`.

These stay as they are, on the user's word:

- The similarity's thresholds stay in `SimilarityLayer` (hd_trio's `render/layers/similarity/`).
- The 2D and 3D flow layers stay separate until the flow is finished: their code is not shared and their files are not regrouped.
- `CropLayer` stays in `modules/render/modules/perception`, because it cuts the image to the pose model's crop.

The pixel buffer and fence code of `general/screen_recording` is not in this plan: `gl.PixelBufferPool` holds it, and `ScreenCapture` and `ScreenPreview` use it (GL plan D1, built in d1be9840). The pack and unpack alignment constants and their set-back in those two files go in GL's alignment item, where every transfer sets its own alignment.

## A. Monitoring: viewports, and each stage's monitors

The viewports and each stage's two monitors are built in deep_flow and low_flow ([RENDER.md](RENDER.md#viewports)); the check is left. What a stage computes stays in its settings; how a monitor draws is the monitor's.

1. **A5 Check.** In both apps, by his eye: up to four viewports, the empty ones taking no screen, two textures of one stage over each other, the order set in the lists, viewport 0 alone as the output; the render's GPU time with monitors off the same as before.

A viewport in a window of its own (after the GL window probe of what an extra window costs) comes after A, on the same `viewports`. 

Rules it touches: none; A5 is a check.
