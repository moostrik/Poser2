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

## A. The screens' chain: one stage per job, each with ports to monitor

The chain per screen, in the data's order: `view`, `color`, `figure`, `similarity_mask`, `motion`, `bridge`,
`fluid`, `final`. Each is a stage with its ports, its group on the flow tab in that order, and a monitor that picks
one of its ports (`Monitor2DLayerSettings`), as the flow stages have now; the look stays as it is. Today the screens' pose
lines (`view_pose`), the silhouette and the final picture have no ports, their settings sit in the render tab (`view_pose`, `silhouette`)
or the flow tab (`lut`), and their monitors show only the finished picture (`EmptyLayerSettings` kinds); `FlowStage`
has `VIEW` to `FLUID` only; the render tab holds `stage`, `freeze_frame`, `viewports`, `view_pose`, `silhouette`,
`window` and the flow tab `view`, `color`, `motion`, `bridge`, `fluid`, `lut` **(seen)**. After it the render tab is
`stage`, `freeze_frame`, `viewports`, `window` and the flow tab `view`, `color`, `figure`, `similarity_mask`,
`motion`, `bridge`, `fluid`, `lut` (the final stage's). The perception, camera readings, time series, pose and motion
time monitors stay monitors that draw data.

1. **The color stage: the players' colors and what is made from them, per camera.** Problem: its settings are one
   flat list, `TrackColorLayerSettings` inheriting the foreground's grade (`ForegroundSettings`, 13 fields) with the
   three player colors after it, so the panel mixes the players' colors with the image's grade; `Foreground` only
   wraps `Colorize` and renames its port `look`; the stage, its readers and the settings say "track color"
   (`TrackColorLayer`, `_track_color`, `_track_colors`) beside "player color" (`player_0`..`player_2`,
   `player_colors`) **(seen)**. Each screen's silhouette fills every camera's mask with that camera's color, 9 fills a
   tick for 3 screens where 3 would do **(seen)**. Fix: `PlayerColorLayer` and `PlayerColorLayerSettings`, its
   settings two groups, `players` (the three colors) and `foreground` (the grade), instead of inheritance; its ports
   `color`, the player's color in one texel, which the bridge takes as low_flow's takes its color image
   (`BridgeInput`), `mask`, new, the view's mask filled with the player's color, made once per camera, and
   `foreground`, the view's image graded toward it, the mask its alpha; `Foreground` and `Colorize` become one class;
   "track color" becomes "player color" everywhere it names this. The saved values move and rename with it, none lost
   (the flow presets' `color`). Check: hd_trio tests and pyright; the color's monitor, its `mask` port included, by
   him.
2. **The figure: the screens' pose lines, hd_trio's own stage with ports.** Problem: the screens' lines
   (`view_pose`) and the intro figure's (`intro_pose`) are `ViewPoseLayer`s, which sit in
   `modules/render/modules/pose/lines/view_pose_layer.py` with `ViewPoseLayerSettings`, `PosePlacement` and
   `landmark_midpoint`, though only hd_trio uses them **(seen)**; their group is the render tab's `view_pose`, they
   have no ports, and "view pose" names them. Each draws the points its `ViewWindow` placed at the view's capture
   (`crop_pose_points`), so the lines lie on the view's image **(seen)**. Fix: the four move to
   `apps/hd_trio/render/layers/` as the stage `figure`: its layer and settings class (names: question, his), its
   ports `player` and `intro` (the intro figure's), `ChainLayers.figure`, `FlowStage.FIGURE`; its group,
   `RenderSettings.view_pose` now, becomes `FlowSettings.figure` after the color; the intro's look stays in the
   intro (`sequencer.intro.pose`); `Monitor.VIEW_POSE` becomes `Monitor.FIGURE`, a `Monitor2DLayerSettings` kind;
   "view pose" goes from the code and the documents. It draws as now, from `crop_pose_points`, with `draw_anchors`.
   The general `PoseLineLayer` and the pose monitor stay as they are. The saved values keep their names
   (`line_width`, `line_smooth`, `use_scores`, `draw_anchors`), moved from `render.view_pose` in `umu.json` and
   `studio.json` into the flow presets' `figure`, and the viewports presets' monitor name. Check: hd_trio tests and
   pyright; the lines on the screens by him.
3. **The silhouette: the similarity mask, a stage with ports.** Problem: it draws each camera's mask in its player's
   color, weighted by the players' similarity, and its own mask mixed with the foreground as the players move alike
   **(seen)**; its name says neither, its settings sit in the render tab beside what serves the operator's window,
   and its steps sit in private Fbos. Fix: renamed `similarity_mask` and moved from
   `modules/render/modules/pose/similarity_silhouette_layer.py`, which only hd_trio uses **(seen)**, to
   `apps/hd_trio/render/layers/` (`SimilarityMaskLayer`, `SimilarityMaskLayerSettings`, `ChainLayers.similarity_mask`, `Monitor.SIMILARITY_MASK`, `render_states.py`, the
   documents), its group moved from `RenderSettings` to `FlowSettings` after the figure, in the data's order: it
   reads the color stages' ports (step 1), not the fluid. It reads every camera's `mask` and its own `foreground` and
   keeps what depends on the similarity and the motion: its ports `own_mix` (the own `mask` and the `foreground`)
   and `output` (the weighted composite), `FlowStage.SIMILARITY_MASK`; `Monitor.SIMILARITY_MASK` becomes a
   `Monitor2DLayerSettings` kind showing its output first. The saved values move and rename with it, none lost: from
   `render` in `umu.json` and `studio.json` into the flow presets, and the viewports presets' monitor name. Check:
   hd_trio tests (the flow presets load with nothing left over) and pyright; the panel by him.
4. **The final picture: a stage with ports.** Problem: the states compose the figure, the intro figure, the
   silhouette and the fluid, each at the state's weight, into the composite, which draws them through the LUT
   (`StateLayer.compose`, `LayerCompositor`, `LutGrade`) **(seen)**; it has no ports, and `Monitor.FINAL` shows only
   the graded picture. Fix: the composite is the chain's last stage, `FlowStage.FINAL`, its ports `composite` (the
   layers composed, before the LUT) and `graded` (after it, what the screen shows), its settings the `lut` group, last
   on the flow tab; the states keep composing it with their weights. `Monitor.FINAL` becomes a
   `Monitor2DLayerSettings` kind showing `graded` first. `_wire_monitors` hands every stage's ports on. The docstrings
   of `RenderSettings` and `FlowSettings`, and HD_TRIO.md, follow. Check: hd_trio tests and pyright; the final
   monitor by him.
5. **The states' fluid fade in the fluid.** Problem: the states fade the fluid in and out by its layer's opacity in
   the final picture: `WelcomeInState` out, `FluidState` in, `EnjoyInState` and the play states at 1,
   `ConclusionState` out, `OutroState` in (`StateLayer.compose`, `render_states.py`), while the fluid simulates at
   full and its picture (`Fluid2D`'s density as RGB, premultiplied, `DensityToRgb2D`) is made at full **(seen)**. So
   the final stage carries a fluid look, and the fluid's monitor never shows it. It is the museum version's design
   (main's `render_stages.py`, the show stages, by 66e013165) and came over with the states (7c576b43f) **(seen)**.
   The motion fade reaches the fluid by a side method: `_run_fluids` calls `MotionFadeFluid2DLayer.set_motion`,
   which writes `MotionFadeFluid2D.fade_time`, a plain attribute its `_advect_density` reads **(seen)**. Fix, in hd_trio
   only, `modules/` untouched: hd_trio's fluid takes its own input, a `FluidInput` subclass with two more values, the
   player's `AngleMotion` and the states' level, 0 to 1 (`FluidInput` is a dataclass with a default, so they take
   defaults);
   the states store the level per screen in the render, as they store the similarity scale
   (`set_similarity_scale`), and `_run_fluids` puts both into the fluid's input with the injections
   (`set_input`). `MotionFadeFluid2DLayer` reads both in its update: the fade from the motion, as now, and its
   picture at the level, drawn from `Fluid2D.picture` into a picture of its own that its `texture` and `output` give,
   one full-screen pass a screen a tick more **(deduction)**; the states
   compose the fluid at 1. `set_motion` and the attribute write go. The picture is the density's premultiplied color,
   so scaling it there gives the picture the compositor's opacity gives now, and the look stays **(deduction)**. Name
   of the level: question (his). Check: hd_trio tests and pyright; the states' fades on the screens by him.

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

- Keep settings files in sync with code changes: every step (`umu.json`, `studio.json`, the flow and viewports presets)
- A panel holds the settings of its classes, a group each, in the order of its pipeline or execution: the flow tab, steps 1–4
- Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change: "player color", "figure", "similarity mask"
- A layer that is not general and that one app uses sits in `apps/<app>/render/layers/`: steps 2 and 3
- Rely on running the real-time system for integration: the on-location camera test
