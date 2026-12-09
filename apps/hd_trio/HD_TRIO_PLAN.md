# hd_trio's plan

What is next for hd_trio, the app in [HD_TRIO.md](HD_TRIO.md): bring it in line with deep-flow's refactored modules,
step by step, module by module, then install it on location. **(seen)** marks what was read in the code (deep-flow at
cdd06cc4b), **(deduction)** what is inferred.

`main` is the hd_trio running at the museum, the working version; deep-flow is the target. Each pipeline is rebuilt
in turn: camera and perception, flow and render, pose. low_flow is the example. The three OAK-D cameras, one player
each, one fluid per screen, the sequencer's states, the intro figure, the Art-Net bars and the OSC to Max stay what they
are; old `.h5` pose recordings are read only by the research converter (h5py), and hd_trio writes none
(his card 2026-12-09). The OAK-D keeps its reprojection (rotation, mirror, warp, not cylindrical). It need not look
as it does today. Each topic moves its own settings into the tab of main's section that builds it, in the data's order
(camera, perception, pose, flow, render, sequencer, inout), and updates the documents it makes stale.

## A. The chain's layers in the flow's settings

1. **The color stage: the players' colors and what is made from them, per camera.** Problem: its settings are one
   flat list, `TrackColorLayerSettings` inheriting the foreground's grade (`ForegroundSettings`, 13 fields) with the
   three player colors after it, so the panel mixes the players' colors with the image's grade; `Foreground` only
   wraps `Colorize` and renames its port `look`; the stage, its readers and the settings say "track color"
   (`TrackColorLayer`, `_track_color`, `_track_colors`) beside "player color" (`player_0`..`player_2`,
   `player_colors`) **(seen)**. Each screen's silhouette fills every camera's mask with that camera's color, 9 fills a
   tick for 3 screens where 3 would do **(seen)**. Fix: `PlayerColorLayer` and `PlayerColorLayerSettings`, its
   settings two groups, `players` (the three colors) and `foreground` (the grade), instead of inheritance; its outputs
   `color`, the player's color in one texel, which the bridge takes as low_flow's takes its color image
   (`BridgeInput`), `mask`, new, the view's mask filled with the player's color, made once per camera, and
   `foreground`, the view's image graded toward it, the mask its alpha; `Foreground` and `Colorize` become one class;
   "track color" becomes "player color" everywhere it names this. The saved values move and rename with it, none lost
   (the flow presets' `color`). Check: hd_trio tests and pyright; the color's monitor by him.
2. **`view_pose` and the silhouette into the flow chain's settings, the silhouette as `similarity_mask`.** Problem:
   both are layers of the chain the screens show, drawn every tick and composed in most states (`render/chain.py`
   `CHAIN`, `render_states.py`) **(seen)**, yet their settings sit in the render tab beside what serves the operator's
   window. The render tab now: `stage`, `freeze_frame`, `viewports`, `view_pose`, `silhouette`, `window`; the flow
   tab: `view`, `color`, `motion`, `bridge`, `fluid`, `lut` **(seen)**. The silhouette draws each camera's mask in its
   player's color, weighted by the players' similarity **(seen)**; its name says neither. Its monitor shows only the
   finished picture (`Monitor.SILHOUETTE`, an `EmptyLayerSettings` kind), while each flow stage's monitor picks one of
   the stage's ports (`Monitor2DLayerSettings.texture`); its steps sit in private Fbos **(seen)**. Fix:
   `RenderSettings.view_pose` and `.silhouette` move to `FlowSettings`: the view pose after the color, the layer it is
   drawn on; the silhouette, renamed `similarity_mask` (`SimilarityMaskLayer`, `SimilarityMaskLayerSettings`,
   `ChainLayers.similarity_mask`, `Monitor.SIMILARITY_MASK`, `render_states.py`, the documents), after the view pose,
   in the data's order: it reads the color stages' outputs, not the fluid, and only the final picture puts it over
   the fluid (`LayerCompositor([fluid, similarity_mask])`), as `CHAIN` already orders it. The flow tab becomes `view`,
   `color`, `view_pose`, `similarity_mask`, `motion`, `bridge`, `fluid`, `lut` and the render tab `stage`,
   `freeze_frame`, `viewports`, `window`. `HdTrioRender` reads both from the flow's settings. `SimilarityMaskLayer`
   reads every camera's `mask` from the color stages (step 1) and keeps what depends on the similarity and the motion:
   the own mix (the own `mask` and the `foreground`) and the weighted output, its `ports`. `FlowStage` gets
   `SIMILARITY_MASK` after `COLOR`, `_wire_monitors` hands its ports on, and `Monitor.SIMILARITY_MASK` becomes a
   `Monitor2DLayerSettings` kind showing its output first, as low_flow's stages; `VIEW_POSE` and `FINAL` stay kinds
   without settings. The saved values move and rename with them, none lost: from `render` in `umu.json` and
   `studio.json` into the flow presets (`data/presets/FlowSettings/studio.json`, `umu.json`), and the viewports
   presets' monitor name. The docstrings of `RenderSettings` and `FlowSettings`, and HD_TRIO.md, follow. Check: hd_trio
   tests (the flow presets load with nothing left over) and pyright; the panel by him.
3. **One class draws a pose's lines.** Problem: two classes draw the player's pose as lines on the centered view,
   both with `PosePointLines` and both placed by the view's `ViewWindow` **(seen)**: `ViewPoseLayer`, the screens'
   `view_pose` and the intro figure's `intro_pose`, takes the points the window placed at the view's capture
   (`crop_pose_points`) and draws them every tick, with `line_width`, `line_smooth`, `use_scores` and `draw_anchors`
   (the shoulders', hips' and ankles' midpoints); `PoseLineLayer`, the pose monitor's lines since 0b8fb792, reads a
   stage's pose from a board, has the window place its points (`PointPlacement`) and draws again only when the pose,
   the window or the look changed, with `use_scores` and `color`, its width and smoothing set by its owner. The
   screens' lines lie on the view's image, which is at its capture time, so the view's window is placed from the pose
   at that time (`pose_at`, bc3ff0f2) and `ViewPoseLayer` draws that pose **(seen)**. Fix: `PoseLineLayer` is the one
   class, its pose from a source it is given instead of a board's stage: the pose monitor's, its board at its stage
   (`board.get_frame(stage, track_id)`, as now); `view_pose`'s, the pose its view's window was placed with, kept by
   the window (`ViewWindow.pose`, the frame of its `update`), so the lines stay at the image's capture time; the intro
   figure's `intro_pose` the same, from the intro's window. Each is placed by its window and drawn in the color it is
   handed (`color`: the player's, the intro's); `view_pose` and `intro_pose` stay layers the states compose into the
   final picture through the LUT (`StateLayer.compose`, with the fluid and the silhouette, which carries the foreground) **(seen)**; the pose
   monitor keeps its own `color`, or the player's with `player_color`, and draws only into a viewport. `draw_anchors` moves to `PoseLineLayerSettings`; `ViewPoseLayer`, `ViewPoseLayerSettings`,
   `PosePlacement` and `ViewWindow.crop_pose_points` go. The pose monitor and the `VIEW_POSE` monitor stay two
   monitors of one class: the first a stage's pose with its features, for the operator, the second the screens'
   layer. Nothing on the screens changes **(deduction)**. The saved values keep their names (`line_width`,
   `line_smooth`, `use_scores`, `draw_anchors`) in `view_pose` and the intro's `pose`. Check: hd_trio tests and
   pyright; the lines on the screens and in the pose monitor by him.

## On location (later)

The refactored app goes to the site PC, which runs the old hd_trio until these pass (Matthias, 2026-12-06).

- **The camera test.** Problem: hd_trio's cameras on location (OAK-1 W, IMX378 at `P1080`) have not run the
  refactored camera code; its lens intrinsics are asked for the full sensor width while the mode reads the middle
  3840 of 4056 columns, so the focal is about 5 % short **(deduction)**; the fix is the camera plan's (its Open,
  [CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). To do at the first open: each unit's `lens:` line reads
  about 92°, a straight edge stays straight from side to side, the frame rate and drops per camera on the pinned bar
  hold over a sequencer run, and a live recording with `mirrored` on (a live frame comes with `flip_h` on, which a -sim clip
  does not) plays back by hand with its poses on the figure.
- **The security and system audit.** Problem: the site PC runs unattended for weeks and has not been checked
  since the old app was installed **(site fact)**. To do, written down per item in HD_TRIO.md's install section:
  Windows and driver updates held as smile's rig is (README, "New PC"); what starts at login; automatic login and
  the account it uses; remote access in use, its accounts and passwords; the firewall's open ports, only what the
  installation needs (OSC to Max, Art-Net) on its network; the antivirus's exclusions; power and sleep settings; the
  clock's time source; disk space and where the logs and recordings grow; the installed Poser2 commit and venv.

## The rules it touches

- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`)
- Rely on running the real-time system for integration: the on-location camera test
