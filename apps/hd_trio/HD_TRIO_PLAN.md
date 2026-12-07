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

## A. Flow and render

- **A1.** The flow and the render are low_flow's, built in one step, the render's chain with the flow in it
  (Matthias, 2026-12-07). The flow is the modules' 2D flow, run as low_flow runs it: view, motion (`render.Motion2DLayer`,
  `LucasKanadeFlow2D`), bridge (`render.Bridge2DLayer`), fluid (`render.Fluid2DLayer`), one chain per camera and one
  fluid per screen. Today hd_trio runs its own copies from `render/layers/flow`: `GradientFlow` on the centered mask,
  per frame, no time step, no gate; `SmoothTrail`, which decays per frame ("delta_time unused") so the trail's length
  follows the frame rate; its own density and temperature bridges and `DensityColorize` **(seen)**. The center
  system stays as it is, apart from the refactor (Matthias, 2026-12-07): the center layers are the flow's view, the
  motion takes the centered image, gated by the centered mask, and the bridge the centered mask, as today's flow
  takes the centered mask **(seen)**; the center settings stay in render.
  hd_trio keeps its color system, one color per player, the track's (Matthias, 2026-12-07): no color stage; the bridge copies
  its `image` as the density's color, white without one **(seen)**, so each camera's bridge takes a texture filled
  with its track color, made by the render and filled again when the colors change; no module changes. The
  temperature from the image's colors goes. The stages run per perception frame, the fluid once a tick, as
  low_flow's `_run_perception_frame` and `_wire_fluid` do.
  The render is the flow apps'. Today hd_trio's render picks its layers from one `Layers` enum through
  two playlists (`LayerSettings.preview`, `final`), draws window 0 as a track row and a preview row per camera and
  windows 1–3 as the cameras' shows, and holds the flow's settings in its own tab (`RenderSettings.motion`,
  `bridge`, `fluid`) **(seen)**. As low_flow: a chain (`render/chain.py`: `ChainLayers`, `CHAIN`, each layer's size,
  tick and per-frame run) in the stages' order; `render.Viewports` of `render.Monitor`s named by a `Monitor` enum:
  the perception monitor (in place of the tracker and pose compositors), each stage's two `Monitor2DLayer`s, the
  show, the time series and the pose monitor (in place of the data layers), the cameras' readings
  (`cam_readings`) in the perception monitor and the motion time (`MotionTimeDraw`) in the pose monitor; `freeze_frame` and `reset_flow`; no
  screen recorder (Matthias, 2026-12-07). Two tabs: `flow` (`FlowSettings`: `motion`, `bridge`, `fluid`), in files of its own; `render` (`RenderSettings`: freeze, viewports,
  colors, monitors, window). hd_trio's own stays in `render/layers/`: the center layers, the view; the show, a compositor of the fluid, the silhouette, the center pose and the intro pose, which `render_states`
  composes per state, its settings in `render`. Window 0 holds the viewports; windows 1–3 each draw their camera's
  show (Matthias, 2026-12-07).
- **A2.** The fluid's per-player values are inputs, not settings. Today the three fluids share one settings object
  and the render writes `fluid.density.fade_time` once per camera each tick, `FADE_TIME_STILL - motion² ×
  FADE_TIME_RANGE` (18 s still, 4 s at full motion), before any fluid steps, so every screen fades with the last
  camera's player **(seen; the effect: deduction)**; the show's states write `similarity_scale` and the center
  geometry's `stage` **(seen)**. The fade that quickens with the player's motion is hd_trio's alone and stays in
  hd_trio (Matthias, 2026-12-07): `MotionFadeFluid2D(Fluid2D)` fades the density by its own fade time, set per tick,
  and `MotionFadeFluid2DLayer(Fluid2DLayer)` builds it in place of the module's fluid and takes the fade time from the render, from its player's
  motion; the modules stay as they are. `Fluid2D` reads the density's fade only in `_advect_density`, from
  `settings.density.fade_time` **(seen)**, so the subclass overrides that method. Each injection's weight (the own
  player's motion, another player's similarity × the show's scale) is set per tick on `Injection.weight` **(seen:
  it exists)**; no setting is written. `render_states` hands the scale and the stage to the layers by a method.
  `similarity_scale` is no setting any more (nor `CenterGroup`'s and the silhouette layer's, which only share it
  down); the user's `stage` keeps a `DISPLAY` `stage_used` beside it. The settings stay the user's, one for all
  three screens.
- **A3.** The copies go. Today `apps/hd_trio/flow` (~1900 lines) and `render/layers/flow` (~720) copy or fork the
  modules' flow and its layers; `time_step.py` and `wall_mode.py` are byte-identical to `modules/flow`'s **(seen)**.
  Both folders are deleted, with `DensityColorize` and the injection channel limit (4 per fluid).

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
  when the recording lacks it) and `arm_record` (cleared when its recording stops). With A2 and B3, none is left.

## D. Checks

| Step | Check |
|------|-------|
| each | hd_trio's tests and pyright; the app started |
| perception (built) | owed: 30 against 60 fps: intro_1 is recorded at 23 fps, so two short studio recordings, three players (Matthias), one at 30 and one at 60, each played back with the same model rates and read for the render's rate, the GPU time per frame and the drops per model; the rate that holds the render at 60 goes in the studio file, umu's measured on its machine at E1. By eye (Matthias): the figure and the mask aligned on the screens |
| A    | -sim: the fluid on the three screens, each fading with its own player; each stage's monitors in the viewports; rough look only |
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
  motion **(deduction)**; and which centered image the motion reads, before or after the cam blend.

## The rules it touches

- Settings connect the user and a component, not two components: A2, B3
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it: A2, B3
- When a panel's groups or their order read wrong, fix the classes they come from, not the panel: A1, B1, C1
- Remove obsolete pathways instead of leaving parallel legacy ones: A1, A3
- Prefer composition over inheritance for runtime assembly: A2, a subclass, as the fade is hd_trio's alone and
  the modules stay unchanged
- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`)
- Rely on running the real-time system for integration: D, E1
