# hd_trio's plan

What is next for hd_trio, the app in [HD_TRIO.md](HD_TRIO.md): bring it in line with deep-flow's refactored modules,
step by step, module by module, then install it on location. What spans the apps is in the
[refactor's plan](../../REFACTOR_PLAN.md), A2. **(seen)** marks what was read in the code (deep-flow at
cdd06cc4b), **(deduction)** what is inferred.

`main` is the hd_trio running at the museum, the working version; deep-flow is the target. Each pipeline is rebuilt
in turn: camera and perception, flow and render, pose. low_flow is the example. The three OAK-D cameras, one player
each, one fluid per screen, the show's states, the intro figure, the Art-Net bars, the OSC to Max and the `.h5` pose
recordings (kept readable) stay what they are. The OAK-D keeps its reprojection (rotation, mirror, warp, not
cylindrical). It need not look as it does today. Each topic moves its own settings into the tab of main's section
that builds it, in the data's order (camera, perception, pose, show, flow, render, inout), and updates the documents it
makes stale.

## A. The view and the color as low_flow's

- **A1.** The center becomes the flow's view stage, built as low_flow's `ViewLayer`, centering the player as today.
  Today the center is five chain layers per camera: `CenterGeometry` (a `LayerBase` that draws nothing), which the
  others read, `CenterMaskLayer`, `CenterCamLayer`, `CenterForegroundLayer` and the center pose (`render.ViewPoseLayer`); the render
  hands the motion `center_cam.texture` and `center_mask.texture` and reads `center_cam.timestamp` by casts; none of
  them has ports, so no monitor shows the view (`FlowStage.VIEW` exists, hd_trio has no `VIEW_0`/`VIEW_1`), and
  `reset_flow` leaves them as they are **(seen)**. The settings are one group per layer (`flow.center`: `geometry`,
  `mask`, `cam`, `foreground`, `pose`, `color`), the show's beside the view's **(seen)**.
  `render/layers/view/` holds `ViewLayer(StageLayer[ViewInput, ViewOutput])` and its parts, each a class of its own
  with its ports, as low_flow's `ViewCrop` and `ViewMask`:
  - `ViewInput`: the perception frame's image (`PerceptionImageLayer`), its capture time and the player's mask cut at
    its box (`cam_mask`, a `BoxImageLayer`), as today's center layers take them.
  - `ViewWindow`, today's `CenterGeometry`: the window that follows the player's lerp pose, the same box, rotation,
    zoom, pinned point and fixed window; it reads the board as today and keeps `set_stage` and `stage_used`;
    `render/tests/test_center_geometry.py` moves with it as `test_view_window.py`.
  - `ViewCrop`, today's `CenterCamLayer`: the image cut at the window, blended over time (`blend_factor`), masked
    (`use_mask`, `mask_opacity`).
  - `ViewMask`, today's `CenterMaskLayer`: the mask cut at the window, guided, blended, dilated, blurred.
  - `ViewOutput`: `image` and `mask`, what the motion and the bridge take, in place of the casts.
  The view updates every tick as the center does now, its window moving with the pose: the same result as today, the
  same view image and mask feeding the motion. Its ports are its parts' textures, and two monitors
  (`VIEW_0`, `VIEW_1`) show them; `reset_flow` resets it with the other stages.
  Settings: `flow.center` becomes `flow.view` (`ViewLayerSettings`: `width`, `height` at today's 1080 × 1920,
  `window` from `CenterGeometrySettings`, `crop` from `CenterCamLayerSettings`, `mask` from
  `CenterMaskLayerSettings`); values kept in `studio.json` and `umu.json`.
- **A2.** The density's color becomes the flow's color stage, between the view and the motion, so the chain is
  low_flow's: view, color, motion, bridge, fluid, each a `StageLayer` with its input, output, ports and monitors, its
  settings group in the flow tab in that order, then `lut`; motion, bridge and fluid are low_flow's already and keep
  their result **(seen)**. Today the render fills a 1×1 `Fbo` per camera with the player's track color
  (`render.colors.track_colors`) and hands it to the bridge (`_fill_track_colors`, `BridgeInput(…,
  self._track_colors[i], …)`), outside the chain and with no monitor **(seen)**. low_flow's color stage
  (`render.ColorLayer`) grades the view's image and hands the bridge `ColorOutput.color` **(seen)**.
  hd_trio's color stage is its own `ColorLayer`-shaped stage, `TrackColorLayer(StageLayer[…, ColorOutput])` in
  `render/layers/color/`: its output `color` is the player's flat track color, the same result as today, and the
  bridge takes it in place of the 1×1 `Fbo`, which goes from the render. Monitors `COLOR_0`, `COLOR_1`. Its settings
  `flow.color`, after `flow.view`, hold only the stage's reset (`StageLayerSettings`, which every `StageLayer` binds
  **(seen)**); the track colors stay in `render.colors`, which the silhouette and the poses read too **(seen)**.
  The foreground (`CenterForegroundLayer`: graded, cel bands, colorized toward the track color) stays what it is today,
  drawn for the show and read by the silhouette, not the density's color.
  Beside the chain, as low_flow draws its pose: the foreground, the silhouette and the center pose (`ViewPoseLayer`),
  each reading the view's window and mask, are monitors of the `Monitor` enum (`FOREGROUND`, `SILHOUETTE`,
  `VIEW_POSE`), their settings the groups of their names in `render.monitors`, as low_flow's `pose_0`; the intro pose
  keeps `intro_sequence.pose`, its window a `ViewWindow` of its own. The show's states compose them as today, so they
  stay show layers of the chain that update every tick, the silhouette after every camera's view and foreground, and
  their monitors point at those layers, as `SHOW` does: the render updates a monitor of its own only while a viewport
  shows it **(seen)**. `Monitor.CENTER` goes for `VIEW_0`/`VIEW_1`; `Monitor` and `MonitorsSettings` gain `view_0`,
  `view_1`, `color_0`, `color_1`, `foreground`, `silhouette`, `view_pose`; the viewports in `studio.json` and
  `umu.json` follow. `render/layers/center/` goes.

## B. Pose

- **B1.** hd_trio's pose pipeline runs low_flow's stages: raw, clean, smooth (the new point estimator), lerp. Today
  it still has PREDICT, its settings files name it (`front_stage`), and `PoseGroup` is grouped by feature while the
  pipeline runs by stage **(seen)**. `PoseGroup` holds `raw`, `clean`, `smooth`, `lerp`, each with its steps in run
  order and its window; `SimilarityFeature`, which holds two analyses, a smoother, an interpolator and the sticky
  filler from different stages **(seen)**, splits into the stages they run in.
- **B2.** The similarity and the correlation keep their inputs. Both read the smooth stage's windows: `Angles`
  (players × frames × joints), `AngleMotion` (players × frames) and, for the similarity, `AngleVelocity`; each
  returns a row per player of `max_players` (per pair) **(seen)**. The new smooth stage gives exactly these
  **(deduction)**; its velocity is now from the points, not a frame difference, so `velocity_tolerance` is set
  again by eye. Their windows in seconds and the similarity's spring follower at lerp are POSE_PLAN A2 and A4, the
  pose thread's; this step takes them as built there.
- **B3.** The render rate reaches the pose by a callback. Today main binds the window's `avg_fps`, a `DISPLAY`
  reading, and copies it into `SetupSettings.render_fps`, shared into the pose's `output_frequency` **(seen)**. The
  window hands its measured rate to main by a callback; `render_fps` goes.

## C. The show and its settings

- **C1.** The show's tab follows the pose. Today sound and Art-Net sit in `inout` before the pose that feeds them,
  `session` last, `panel` between render and session; main builds the OSC sound before the pose pipeline; the intro
  recorder is built in main's session section but set in render; main's DETECTION section holds only
  `configure_features` **(seen)**. The show's tab (sequencer, intro) follows the pose; `inout` (the OSC sound to Max,
  the Art-Net bars) is the last tab, and main builds its parts last, after the render, and wires the pose stages and
  the sequencer to them there, as they only receive what the others make; the session's OSC receiver, which takes the user's commands, stays in `session`. The window card in
  render, as in the flow apps (Matthias, 2026-12-07).
- **C2.** The fields with no reader go. Today `PcGroup.max_players`, `SimilarityFeature.max_players`,
  `OakGroup.num_cams` and `SessionGroup.num_cams` are shared in and read by nothing **(seen)**; `max_players` and
  `num_cams` stay once, at the root.
- **C3.** The last `Field.READWRITE` fields that only the user writes become `EDIT`: `ArtNetBarsSettings.bar`,
  `SessionGroup.name` (or the OSC group id, the user's controller), `IntroSequenceSettings.source_track` (repaired
  when the recording lacks it) and `arm_record` (cleared when its recording stops). With B3, none is left.

## D. Checks

| Step | Check |
|------|-------|
| each | hd_trio's tests and pyright; the app started |
| perception (built) | owed: 30 against 60 fps: intro_1 is recorded at 23 fps, so two short studio recordings, three players (Matthias), one at 30 and one at 60, each played back with the same model rates and read for the render's rate, the GPU time per frame and the drops per model; the rate that holds the render at 60 goes in the studio file, umu's measured on its machine at E1. By eye (Matthias): the figure and the mask aligned on the screens |
| flow and render (built) | owed: -sim, the fluid on the three screens, each fading with its own player; each stage's monitors in the viewports; rough look only |
| A    | -sim: the centering and the silhouette as before; `VIEW_0`/`VIEW_1` and `COLOR_0`/`COLOR_1` show the view and the color; each player's fluid in its flat track color, as today |
| B    | the new estimator by eye (Matthias): jitter at rest, `rest_speed`, `max_horizon`; what is seen goes to the pose thread, which tunes it. Then the fluid's look tuned for real |
| C    | one new hd_trio recording through the rebuilt app at the studio, three players; it becomes the -sim default |

## E. The install on location

The refactored app goes to the site PC, which runs the old hd_trio until these pass (Matthias, 2026-12-06).

- **E1.** The camera test. Problem: hd_trio's cameras on location (OAK-1 W, IMX378 at `P1080`) have not run the
  refactored camera code; its lens intrinsics are asked for the full sensor width while the mode reads the middle
  3840 of 4056 columns, so the focal is about 5 % short **(deduction)**; the fix is the camera plan's (its Open,
  [CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). To do at the first open: each unit's `lens:` line reads
  about 92°, a straight edge stays straight from side to side, the frame rate and drops per camera on the pinned bar
  hold over a show, and a live recording with `mirrored` on (a live frame comes with `flip_h` on, which a -sim clip
  does not) plays back by hand with its poses on the figure.
- **E2.** The security and system audit. Problem: the site PC runs unattended for weeks and has not been checked
  since the old app was installed **(site fact)**. To do, written down per item in HD_TRIO.md's install section:
  Windows and driver updates held as smile's rig is (README, "New PC"); what starts at login; automatic login and
  the account it uses; remote access in use, its accounts and passwords; the firewall's open ports, only what the
  show needs (OSC to Max, Art-Net) on the show network; the antivirus's exclusions; power and sleep settings; the
  clock's time source; disk space and where the logs and recordings grow; the installed Poser2 commit and venv.

## Open

- The centering, done well once the new render runs (Matthias, 2026-12-07): where the flow runs and where it is
  centered, as the center window moves, turns and zooms with the pose **(seen)** and a flow on it measures that as
  motion **(deduction)**; which centered image the motion reads, before or after the cam blend; and running the
  center layers per perception frame, as the flow measures at most once per tick on each camera's newest centered
  frame because they run per tick (20 of 30 frame sets/s in -sim) **(seen)**.

## The rules it touches

- Settings connect the user and a component, not two components: B3
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it: B3
- When a panel's groups or their order read wrong, fix the classes they come from, not the panel: A1, A2, B1, C1
- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`)
- Remove obsolete pathways instead of leaving parallel legacy ones: A1, A2
- Rely on running the real-time system for integration: D, E1
