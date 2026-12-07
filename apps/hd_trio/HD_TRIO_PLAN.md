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

## A. The color and the view as low_flow's

Each step is a difference from low_flow that nobody decided.

- **A1.** The color stage colors the view's image. Today it colorizes RVM's foreground, the crop times the matte
  (`person_segmenter.py`, `foreground`), so its color is dark where the matte is below 1 **(seen)**. low_flow's
  color stage takes the view's image and mask **(seen)**. `Foreground` colorizes the view's image.
- **A2.** The colorized player's alpha. Today `MaskApply` gives that dark color the view's mask as straight alpha, a
  mask other than the one that darkened it **(seen)**. The colorized player keeps the view image's own color, the
  view's mask its alpha, as the silhouette takes it (straight, `AddMix`); every picture the show draws is drawn as
  what it is.
- **A3.** The show draws the silhouette as premultiplied. Today the silhouette's output is its color times its alpha
  (`LayerComposite`), its docstring says "non-premultiplied", and the show draws it as straight alpha
  (`render_states.PREMULTIPLIED` holds only the fluid) **(seen)**. The show draws it as premultiplied, its docstring
  says so.
- **A4.** RVM's mask placed, not guided. Today `ViewMask` guides RVM's mask onto the view's image (b7faa245), so its
  edge reaches past the matte, where the foreground's color is black **(seen)**. low_flow places RVM's mask and
  guides only the camera's own mask over the frame **(seen)**; hd_trio has none. The view places RVM's mask; the
  guide and its settings go.
- **A5.** RVM's mask from the perception frame. Today it is taken into a GL layer of its own (`cam_mask`, a
  `BoxImageLayer`) and drawn again by the view **(seen)**. low_flow's view takes it from the perception frame
  (`segmentation.Image`) **(seen)**; so does hd_trio's, and `cam_mask` goes.
- **A6.** The unused uploads go. Today `cam_crop` is uploaded every frame and read by nothing, and with A1 nothing
  reads `cam_foreground` **(seen)**. Both go.
- **A7.** One LUT. Today the show is drawn through `flow.lut`, one LUT over the whole picture (Matthias's choice), and
  the fluid's own LUT (`flow.fluid.lut`) is in the panel while the show does not use it **(seen)**. It goes from
  hd_trio's panel. The show's monitor, the fluid and the silhouette through the LUT, is `SHOW`, declared before
  `FLUID_0` in `Monitor` while the chain composes the show after the fluid **(seen)**; it moves after `FLUID_1`.
- **A8.** The pose monitor on the centered view. Today it is drawn on the camera image (`chain.py`, its shape
  `perception_image`) **(seen)**; low_flow's in the view's window (`_wire_pose_monitors`), which it hands as an upright
  rect (`PoseMonitorCompositor.set_window`) **(seen)**. hd_trio's window moves, zooms and turns
  (`ViewWindow.source_quad`) **(seen)**, which a rect cannot hold. `PoseMonitorCompositor` takes a window that places
  the pose's points in the view (as `ViewWindow.crop_pose_points` does), low_flow's fixed window the case without a
  turn; hd_trio's pose monitor is drawn in the view's shape, aligned with the centered view.
- **A9.** A background color for the operator's window. Today it clears to transparent black, so what is transparent
  in a monitor reads as black **(seen)**. One background color in `ViewportsSettings` (modules/render, so low_flow
  has it too), cleared before the viewports are drawn; windows 1–3, the show, stay black.

## B. The centering

- **B1.** The centering jitter, fixed where it is made: in the window's follow. Today the box at the pose stage the
  window reads has only the interpolator, no smoother (`BboxFeature`) **(seen)**; the original hd_trio smoothed the
  boxes at the start of the pose chain, which calmed the window but changed every stage after it (Matthias,
  2026-12-07: the right result in the wrong place). The window's follow is smoothed where its position is made,
  in `ViewWindow`, its settings in `flow.view.window`; the pose stages stay as they are.
- **B2.** Where the centering sits in the pipeline. Today the window is worked out in the render each tick from the
  board's pose at the show's stage: the shoulder and hip midpoints, relative to the box, times the box
  (`ViewWindow.update`) **(seen)**, so the window moves with both the points and the box. The flow runs on the
  centered view, so the window's moves, turns and zooms come into the motion as motion **(deduction)**; the view is
  made once per capture, from the newest at a tick, at that tick's window, and the flow measures each view made
  **(seen)**; with the view per tick it measured 20 of 30 frame sets/s in -sim **(seen)**. low_flow runs the view,
  the color, the motion and the bridge on every perception frame (`_run_perception_frame`, `same_tick`) **(seen)**.
  To settle: where the flow runs and where the view is centered (the flow on the camera's fixed window and the
  centering after it, as low_flow's fixed window, or the flow on the centered view), which view image the motion
  reads, and the view per perception frame.

## C. The show and its settings

- **C1.** The show's tab follows the pose. Today sound and Art-Net sit in `inout` before the pose that feeds them,
  `session` last, `panel` between render and session; main builds the OSC sound before the pose pipeline; the intro
  recorder is built in main's session section but set in render; main's DETECTION section holds only
  `configure_features` **(seen)**. The show's tab (sequencer, intro) follows the pose; `inout` (the OSC sound to Max,
  the Art-Net bars) is the last tab, and main builds its parts last, after the render, and wires the pose stages and
  the sequencer to them there, as they only receive what the others make; the session's OSC receiver, which takes
  the user's commands, stays in `session`. The window card in render, as in the flow apps (Matthias, 2026-12-07).
- **C2.** The fields with no reader go. Today `PcGroup.max_players`, `SimilarityFeature.max_players`,
  `OakGroup.num_cams` and `SessionGroup.num_cams` are shared in and read by nothing **(seen)**; `max_players` and
  `num_cams` stay once, at the root.
- **C3.** The last `Field.READWRITE` fields that only the user writes become `EDIT`: `ArtNetBarsSettings.bar`,
  `SessionGroup.name` (or the OSC group id, the user's controller), `IntroSequenceSettings.source_track` (repaired
  when the recording lacks it) and `arm_record` (cleared when its recording stops). With D3, none is left.
- **C4.** The density's fade. Today hd_trio's fluid (`MotionFadeFluid2D`) fades the density by 18 − motion² × 14 s,
  two constants in the render (`FADE_TIME_STILL`, `FADE_TIME_RANGE`), as main did, while the panel shows
  `flow.fluid.density.fade_time` 0, which it does not use **(seen)**. To settle: where the fade is set and shown.

## D. Pose

- **D1.** hd_trio's pose pipeline runs low_flow's stages: raw, clean, smooth (the new point estimator), lerp. Today
  it still has PREDICT, its settings files name it (`front_stage`), and `PoseGroup` is grouped by feature while the
  pipeline runs by stage **(seen)**. `PoseGroup` holds `raw`, `clean`, `smooth`, `lerp`, each with its steps in run
  order and its window; `SimilarityFeature`, which holds two analyses, a smoother, an interpolator and the sticky
  filler from different stages **(seen)**, splits into the stages they run in.
- **D2.** The similarity and the correlation keep their inputs. Both read the smooth stage's windows: `Angles`
  (players × frames × joints), `AngleMotion` (players × frames) and, for the similarity, `AngleVelocity`; each
  returns a row per player of `max_players` (per pair) **(seen)**. The new smooth stage gives exactly these
  **(deduction)**; its velocity is now from the points, not a frame difference, so `velocity_tolerance` is set
  again by eye. Their windows in seconds and the similarity's spring follower at lerp are POSE_PLAN A2 and A4, the
  pose thread's; this step takes them as built there.
- **D3.** The render rate reaches the pose by a callback. Today main binds the window's `avg_fps`, a `DISPLAY`
  reading, and copies it into `SetupSettings.render_fps`, shared into the pose's `output_frequency` **(seen)**. The
  window hands its measured rate to main by a callback; `render_fps` goes.

## E. Checks

| Step | Check |
|------|-------|
| each | hd_trio's tests and pyright; the app started |
| perception (built) | owed: 30 against 60 fps: intro_1 is recorded at 23 fps, so two short studio recordings, three players (Matthias), one at 30 and one at 60, each played back with the same model rates and read for the render's rate, the GPU time per frame and the drops per model; the rate that holds the render at 60 goes in the studio file, umu's measured on its machine at F1. By eye (Matthias): the figure and the mask aligned on the screens |
| flow and render (built) | owed: -sim, the fluid on the three screens, each fading with its own player; each stage's monitors in the viewports; rough look only |
| view and color (built) | owed: -sim, the centering and the silhouette as before; `VIEW_0`/`VIEW_1` show the view; `COLOR_0`/`COLOR_1` show the colorized player and the track color; `VIEW_POSE`, `SILHOUETTE` show the show's layers; each player's fluid in its flat track color, as today; the foreground's settings in the flow tab's color card, the silhouette's and the center pose's in the render tab; the mask's edge on the player's outline on `VIEW_0`/`VIEW_1`, by eye against today's (Matthias); the colorized player's blend, now once per capture, by eye |
| A1, A2 | -sim: the colorized player as before, its edge on the player's outline, on `COLOR_0`/`COLOR_1` (Matthias) |
| A3   | -sim: no black rim on the silhouette on the screens (Matthias) |
| A4, A5 | -sim: the mask on `VIEW_0`/`VIEW_1` as RVM's, on the player (Matthias) |
| A6   | the app started; nothing reads the layers that went |
| A7   | the flow tab's fluid card without a LUT; the show through `flow.lut` as before; `SHOW` after the fluid's monitors in the viewports' lists |
| A8   | -sim: the pose monitor on the centered view, on the player while the window turns (Matthias); low_flow's pose monitor as before |
| A9   | the background color behind the monitors; windows 1–3 black (Matthias) |
| B1   | -sim: the view still while the player stands still, and the window follows a step at once, by eye (Matthias) |
| B2   | -sim: the place decided; the motion monitor still while the player stands still and the window holds |
| C    | one new hd_trio recording through the rebuilt app at the studio, three players; it becomes the -sim default |
| D    | the new estimator by eye (Matthias): jitter at rest, `rest_speed`, `max_horizon`; what is seen goes to the pose thread, which tunes it. Then the fluid's look tuned for real |

## F. The install on location

The refactored app goes to the site PC, which runs the old hd_trio until these pass (Matthias, 2026-12-06).

- **F1.** The camera test. Problem: hd_trio's cameras on location (OAK-1 W, IMX378 at `P1080`) have not run the
  refactored camera code; its lens intrinsics are asked for the full sensor width while the mode reads the middle
  3840 of 4056 columns, so the focal is about 5 % short **(deduction)**; the fix is the camera plan's (its Open,
  [CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). To do at the first open: each unit's `lens:` line reads
  about 92°, a straight edge stays straight from side to side, the frame rate and drops per camera on the pinned bar
  hold over a show, and a live recording with `mirrored` on (a live frame comes with `flip_h` on, which a -sim clip
  does not) plays back by hand with its poses on the figure.
- **F2.** The security and system audit. Problem: the site PC runs unattended for weeks and has not been checked
  since the old app was installed **(site fact)**. To do, written down per item in HD_TRIO.md's install section:
  Windows and driver updates held as smile's rig is (README, "New PC"); what starts at login; automatic login and
  the account it uses; remote access in use, its accounts and passwords; the firewall's open ports, only what the
  show needs (OSC to Max, Art-Net) on the show network; the antivirus's exclusions; power and sleep settings; the
  clock's time source; disk space and where the logs and recordings grow; the installed Poser2 commit and venv.

## The rules it touches

- Fix a problem where it is made, not where it shows: A1, A3, B1
- A value derived from pose data, a threshold on it included, is the pipeline's and so are its settings: B1, B2
- Settings connect the user and a component, not two components: D3
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it: D3
- When a panel's groups or their order read wrong, fix the classes they come from, not the panel: A7, C1, D1
- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`)
- Rely on running the real-time system for integration: E, F1
