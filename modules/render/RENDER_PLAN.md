# Render plan

What is left to do in `modules/render`.

These stay as they are, on the user's word:

- The similarity silhouette's thresholds stay in `SimilaritySilhouetteLayer`.
- The 2D and 3D flow layers stay separate until the flow is finished: their code is not shared and their files are not regrouped.
- `CropLayer` stays in `modules/inference`, because it cuts the image to an inference crop.

The pixel buffer and fence code of `general/screen_recording` is not in this plan: `gl.PixelBufferPool` holds it, and `ScreenCapture` and `ScreenPreview` use it (GL plan D1, built in d1be9840). The pack and unpack alignment constants and their set-back in those two files go in GL's alignment item, where every transfer sets its own alignment.

## A. Monitoring: viewers, and each stage's monitors

The viewers and each stage's two monitors are built in deep_flow and low_flow ([RENDER.md](RENDER.md#viewers)); the check is left. What a stage computes stays in its settings; how a monitor draws is the monitor's.

1. **A5 Check.** In both apps, by his eye: three viewers, two textures of one stage over each other, a former stage over a latter by `z`, viewer 0 alone as the show; the render's GPU time with monitors off the same as before.
2. **A6 The pose monitor.** The problem today: the view draws the pose itself (`ViewInput.pose`, `_place_pose`, `crop_pose_points`, `lost`), so the pose monitor draws what a stage of the flow placed, at the stage and on the frame the render wired, and other stages cannot be drawn over the view. And in the flow apps CROP mode with `use_gpu_crop` draws lines over nothing, because no crop is ever put on the board **(seen)**. What it becomes:
   - A general pose monitor: it is fed a `window` (a rect on the camera image) and a stage, and draws that stage's pose, one player, the lowest track id, inside the window. It does not know whether the window comes from a crop, the input or the view; the flow apps feed it the view's window.
   - It is built on `PoseLineLayer`, given a window, redrawn when the pose, the window or a look setting changes. The mapping from box to window is in `Points2D`; the view's `place_points` goes.
   - One `PoseMonitorCompositor` in `modules/render/shared`, in place of the two identical ones in deep_flow and low_flow. `ViewPoseLayer` stays for hd_trio, `PoseDraw` for the input monitor and `TrackerCompositor`.
   - The view holds no pose; CROP mode goes, with the `cam_image` and `cam_crop` layers, `set_camera_image` and the image mixins on the flow apps' boards.
   - The input monitor keeps its pose option, in anatomical colors.
   - Freeze frame holds everything through a held board: while frozen the reads give what was there when it was switched on, and a changed monitor setting redraws on it.
   - The settings files move with the schema; FLOW.md, MONITOR.md, RENDER.md and the docstrings follow.
   - Tests: the window placing and the hold.

A viewer in a window of its own (after the GL window probe of what an extra window costs) comes after A, on the same `viewers`. 

Questions:

- `show`'s new name is not chosen yet; A uses whatever name it has when built.

Rules it touches:

- panels.md: settings mirror the code; a monitor shows the structure.
- Keep presets and settings schemas in sync with code changes.
- Name a concept after what it is in the domain: viewer, monitor.
- Remove obsolete pathways instead of leaving parallel legacy ones: the playlists and main/debug pairs go, CROP mode and the view's pose too.
- Pose pipeline owns pose-derived values: the monitor draws, the view does not place the pose.
- A layer more than one app uses sits in `shared/`: the one `PoseMonitorCompositor`.
- Prefer to redraw a layer only when what it draws has changed.
- Share runtime data through `modules/board/`: the held board.
