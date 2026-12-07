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

## A. The show and its settings

- **A1.** The show's tab follows the pose. Today sound and Art-Net sit in `inout` before the pose that feeds them,
  `session` last, `panel` between render and session; main builds the OSC sound before the pose pipeline; the intro
  recorder is built in main's session section but set in render; main's DETECTION section holds only
  `configure_features` **(seen)**. The show's tab (sequencer, intro) follows the pose; `inout` (the OSC sound to Max,
  the Art-Net bars) is the last tab, and main builds its parts last, after the render, and wires the pose stages and
  the sequencer to them there, as they only receive what the others make; the session's OSC receiver, which takes
  the user's commands, stays in `session`. The window card in render, as in the flow apps (Matthias, 2026-12-07).
- **A2.** The fields with no reader go. Today `PcGroup.max_players`, `SimilarityFeature.max_players`,
  `OakGroup.num_cams` and `SessionGroup.num_cams` are shared in and read by nothing **(seen)**; `max_players` and
  `num_cams` stay once, at the root.
- **A3.** The last `Field.READWRITE` fields that only the user writes become `EDIT`: `ArtNetBarsSettings.bar`,
  `SessionGroup.name` (or the OSC group id, the user's controller), `IntroSequenceSettings.source_track` (repaired
  when the recording lacks it) and `arm_record` (cleared when its recording stops). With B5, none is left.

## B. Pose

- **B1.** hd_trio's pose pipeline runs low_flow's stages, one to one: raw, clean, smooth (the point estimator, in
  the image; the angles and their velocity read from it), lerp (the dead-reckoning interpolator to the tick's time,
  the motion's spring follower, the motion gate). Today hd_trio smooths the points relative to the box, then the
  angles and the velocity again each with a One Euro, has PREDICT (predictor, sticky fillers) and carries the box,
  points, angles, velocity and similarity to the tick by a chase each **(seen)**. hd_trio adds its similarity's group
  steps at smooth (the result hold, the sticky filler), and carries the similarity to the tick as B3 does.
  PREDICT goes: from `Stage`, from every stage the show hands (the sequencer, the intro, the OSC sound, the Art-Net
  bars), each reader's stage read at the build, from `PerceptionMonitorPose` and the pose monitors' stage choices
  **(seen)**, from hd_trio's tests, and from the stage fields in `umu.json` and `studio.json` (`front_stage` and every
  field set to it). hd_trio records every stage, PREDICT too (`pose_recorder.submit_frames` per stage) **(seen)**; an
  old recording with a PREDICT track still plays, the recorder finding its tracks by name, and the intro reads a
  stage that still exists. `PoseGroup`, grouped by feature today while the pipeline runs by stage **(seen)**, holds
  `raw`, `clean`, `smooth`, `lerp`, low_flow's classes with the similarity's settings in smooth and lerp;
  `SimilarityFeature`, which holds two analyses, a smoother, an interpolator and the sticky filler from different
  stages **(seen)**, splits into them.
- **B2.** The window analytics count in seconds. Today they count their window and their largest lag in frames
  (`window_length` 30, `max_lag` 15), and only hd_trio uses them **(seen)**; a frame is not a fixed time, so one
  settings file means another duration at another pose rate **(deduction)**. The window and the lag are set in
  seconds and converted to a count with the pose rate, the root's `input_fps`, which the interpolator's
  `input_frequency` shares too (Matthias, 2026-11-27). The window holds a slot for every frame, a missing one too
  (`window/window_node.py`) **(seen)**, so it needs no stamp per value. The settings files follow.
- **B3.** The analytics' result crosses to the tick by the spring follower, its only smoothing. Today a One Euro
  smooths the result at smooth, and a chase carries it to the tick, which counts its responsiveness and friction per
  tick (`nodes/_utils/array_chase.py`) **(seen)**, so the same settings follow faster at a higher tick rate and have
  no unit **(deduction)**. The One Euro goes; the spring follower is built (`SpringFollower`, `follow_time` in ms)
  **(seen)** and takes the chase's place, as a step at lerp on `Similarity`, as low_flow's on `AngleMotion`: the
  tick's pose is the newest frame's with its points carried on, so it holds the result as smooth stamped it
  **(seen)**. Tuned again by eye (Matthias, 2026-12-07).
- **B4.** The correlation keeps its inputs. The show runs on the correlation: `window_correlation.enabled` is on and
  `window_similarity.enabled` off in `umu.json` and `studio.json`; both hand their result to one hold, which stamps it
  as `Similarity` and `LeaderScore` for the fluid's cross-camera injections, the silhouette, the OSC sound and the
  group sync **(seen)**; they read it at lerp, followed by B3. The correlation reads the smooth stage's `Angles`
  (players × frames × joints) and `AngleMotion` (players × frames) windows and returns a row per player of
  `max_players` **(seen)**; the new smooth stage gives exactly these, its angles from the once-smoothed points
  **(deduction)**. A joint the estimator lost is NaN in the windows, with no sticky fill **(seen)**; the correlation
  leaves it out (POSE_PLAN A3) **(seen)**. hd_trio no longer runs `WindowSimilarity` (Matthias, 2026-12-07): it
  goes from main, from `PoseGroup` and from the settings files, and the correlation alone feeds the hold; the module
  keeps it, though no other app runs it **(seen)**. The correlation's result keeps the name `Similarity`: the
  feature, the hold, the filler, the settings and the OSC (Matthias, 2026-12-07).
- **B5.** The render rate reaches the pose by a callback. Today main binds the window's `avg_fps`, a `DISPLAY`
  reading, and copies it into `SetupSettings.render_fps`, shared into the pose's `output_frequency` **(seen)**. The
  window hands its measured rate to main by a callback; `render_fps` goes.

## C. The centering

- **C1.** The centering follows the pose's points in the image. Today the window takes the shoulder and hip
  midpoints relative to the box, times the box (`ViewWindow.update`), at SMOOTH, where a Euro smoother smooths the
  points relative to the box and the box is not smoothed **(seen)**; so the smoothed points lag while the box jumps,
  and the box's jitter goes into the window's position, scale and rotation **(deduction)**. With B1, the smooth
  stage's point estimator gives the points in the image (`ImagePoints2D`), and lerp carries them to the tick's time
  **(seen)**. The window, updated on the tick, reads lerp's: the torso's midpoints give the position, the torso line
  the rotation (upright), its length the scale; no box, and no smoother of its own. The pose stages stay as B
  builds them.

## D. Checks

| Step | Check |
|------|-------|
| each | hd_trio's tests and pyright; the app started |
| perception (built) | owed: 30 against 60 fps: intro_1 is recorded at 23 fps, so two short studio recordings, three players (Matthias), one at 30 and one at 60, each played back with the same model rates and read for the render's rate, the GPU time per frame and the drops per model; the rate that holds the render at 60 goes in the studio file, umu's measured on its machine at E1. By eye (Matthias): the figure and the mask aligned on the screens |
| flow and render (built) | owed: -sim, the fluid on the three screens, each fading with its own player; each stage's monitors in the viewports; rough look only |
| view and color (built) | owed: the flow tab's fluid card without a LUT, the show through `flow.lut` as before, low_flow's through its new `flow.lut`, `SHOW` after the fluid's monitors in hd_trio's lists; the background color behind the monitors, windows 1–3 black (Matthias); -sim, the pose monitor on the centered view, on the player while the window turns, and low_flow's as before; the mask on `VIEW_0`/`VIEW_1` as RVM's, on the player; no black rim on the silhouette on the screens and on `SILHOUETTE`; the colorized player as before, its edge on the player's outline, on `COLOR_0`/`COLOR_1`; the centering and the silhouette as before; `VIEW_0`/`VIEW_1` show the view; `COLOR_0`/`COLOR_1` show the colorized player and the track color; `VIEW_POSE`, `SILHOUETTE` show the show's layers; each player's fluid in its flat track color, as today; the foreground's settings in the flow tab's color card, the silhouette's and the center pose's in the render tab; the colorized player's blend, now once per capture, by eye |
| A    | one new hd_trio recording through the rebuilt app at the studio, three players; it becomes the -sim default |
| B    | the pose unit tests: a window of 1 s holds 25 slots at 25 poses a second and 30 at 30; an old `.h5` recording with a PREDICT track plays, and the intro plays from a stage that exists; the new estimator by eye (Matthias): jitter at rest, `rest_speed`, `max_horizon`; what is seen goes to the pose thread, which tunes it. Then the fluid's look tuned for real |
| C1   | -sim: the view still while the player stands still, upright, no jitter in its position, scale and rotation, and the window follows a step at once, by eye (Matthias) |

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

## Open questions

- The density's fade. Today hd_trio's fluid (`MotionFadeFluid2D`) fades the density by 18 − motion² × 14 s,
  two constants in the render (`FADE_TIME_STILL`, `FADE_TIME_RANGE`), as main did, while the panel shows
  `flow.fluid.density.fade_time` 0, which it does not use **(seen)**. Where is the fade set and shown?
- Where the centering sits in the pipeline. Today the window is worked out in the render each tick from the
  board's pose at the show's stage (`ViewWindow.update`) **(seen)**. The flow runs on the centered view, so the
  window's moves, turns and zooms come into the motion as motion **(deduction)**; the view is made once per capture,
  from the newest at a tick, at that tick's window, and the flow measures each view made **(seen)**; with the view
  per tick it measured 20 of 30 frame sets/s in -sim **(seen)**. low_flow runs the view, the color, the motion and
  the bridge on every perception frame (`_run_perception_frame`, `same_tick`) **(seen)**. Open: where the flow
  runs and where the view is centered (the flow on the camera's fixed window and the centering after it, as
  low_flow's fixed window, or the flow on the centered view), which view image the motion reads, and the view per
  perception frame.

## The rules it touches

- Fix a problem where it is made, not where it shows: C1
- A value derived from pose data, a threshold on it included, is the pipeline's and so are its settings: C1
- A setting follows the quantity it controls, in a form that is easy to set: B2, B3
- Settings connect the user and a component, not two components: B5
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it: B5
- When a panel's groups or their order read wrong, fix the classes they come from, not the panel: A1, B1
- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`)
- Rely on running the real-time system for integration: D, E1
