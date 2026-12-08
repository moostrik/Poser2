# hd_trio's plan

What is next for hd_trio, the app in [HD_TRIO.md](HD_TRIO.md): bring it in line with deep-flow's refactored modules,
step by step, module by module, then install it on location. What spans the apps is in the
[refactor's plan](../../REFACTOR_PLAN.md), A2. **(seen)** marks what was read in the code (deep-flow at
cdd06cc4b), **(deduction)** what is inferred.

`main` is the hd_trio running at the museum, the working version; deep-flow is the target. Each pipeline is rebuilt
in turn: camera and perception, flow and render, pose. low_flow is the example. The three OAK-D cameras, one player
each, one fluid per screen, the sequencer's states, the intro figure, the Art-Net bars, the OSC to Max and the `.h5` pose
recordings (kept readable) stay what they are. The OAK-D keeps its reprojection (rotation, mirror, warp, not
cylindrical). It need not look as it does today. Each topic moves its own settings into the tab of main's section
that builds it, in the data's order (camera, perception, pose, sequencer, flow, render, inout), and updates the documents it
makes stale.

## A. Checks

| Step | Check |
|------|-------|
| each | hd_trio's tests and pyright; the app started |
| perception (built) | owed: 30 against 60 fps: intro_1 is recorded at 23 fps, so two short studio recordings, three players (Matthias), one at 30 and one at 60, each played back with the same model rates and read for the render's rate, the GPU time per frame and the drops per model; the rate that holds the render at 60 goes in the studio file, umu's measured on its machine at the on-location camera test. By eye (Matthias): the figure and the mask aligned on the screens |
| flow and render (built) | owed: -sim, the fluid on the three screens, each fading with its own player; each stage's monitors in the viewports; rough look only |
| view and color (built) | owed: the flow tab's fluid card without a LUT, the final picture through `flow.lut` as before, low_flow's through its new `flow.lut`, `FINAL` after the fluid's monitors in hd_trio's lists; the background color behind the monitors, windows 1–3 black (Matthias); -sim, the pose monitor on the centered view, on the player while the window turns, and low_flow's as before; the mask on `VIEW_0`/`VIEW_1` as RVM's, on the player; no black rim on the silhouette on the screens and on `SILHOUETTE`; the colorized player as before, its edge on the player's outline, on `COLOR_0`/`COLOR_1`; the centering and the silhouette as before; `VIEW_0`/`VIEW_1` show the view; `COLOR_0`/`COLOR_1` show the colorized player and the track color; `VIEW_POSE`, `SILHOUETTE` show the final picture's layers; each player's fluid in its flat track color, as today; the foreground's settings in the flow tab's color card, the silhouette's and the center pose's in the render tab; the colorized player's blend, now once per capture, by eye |
| recording | one new hd_trio recording through the rebuilt app at the studio, three players; it becomes the -sim default |
| pose (built) | owed: the similarity follower (750 ms to start) and the interpolator on each tick's time (`step` MEASURED) by eye; the new estimator by eye (Matthias): jitter at rest, `rest_speed`, `max_horizon`; what is seen goes to the pose thread, which tunes it. Then the fluid's look tuned for real |
| the settings' fields (built) | owed: the app started, its log without READWRITE warnings; a sequencer run to its end ends the session's recording |
| intro (built) | owed: -sim through WHITE_POSE to ENJOY_IN: the figure on every screen, from the in to the out marker once, against the old one by eye (Matthias); the rebuilt `20261208-005437_intro_2` copied to umu's PC by hand |
| centering (built) | owed: -sim: the view still while the player stands still, upright, no jitter in its position, scale and rotation, and the window follows a step at once, by eye (Matthias) |

## B. The view per frame

Problem: the view's window reads the pose at the stage the sequencer hands: LERP from WELCOME_IN to PRACTICE, SMOOTH
from ENJOY_IN on (`StateLayer.set_geometry_stage` → `ViewWindow.set_stage`), or the user's `stage` before; `stage_used`
shows it (`ViewWindowSettings`, `flow.view.window`) **(seen)**; SMOOTH changes only when a pose comes, every other frame
**(seen)**. The flow runs on the centered view (Matthias, 2026-12-08), but only on the newest capture of a tick: the view
is cut once per capture at that tick's window, so a tick with two captures of one camera flows one, uncounted
**(seen)**; the tick's LERP window runs ahead of the image it cuts by the latency **(deduction)**. low_flow runs every
perception frame, oldest first, through the image, the view, the color, the motion and the bridge
(`_run_perception_frames`, `_run_perception_frame`, `same_tick`) **(seen)**.

- **B1.** One stage for the window. To do: `ViewWindowSettings.stage` and `stage_used`, `ViewWindow.set_stage` and
  `_stage`, and `StateLayer.set_geometry_stage` with its calls in each state's `enter` go; `flow/umu.json` and
  `flow/studio.json` lose `window.stage`; the intro's window follows the same rule; the tests and HD_TRIO.md's
  sequencer section follow.
- **B2.** Each perception frame through the chain, its window from the pose at its own time (Matthias, 2026-12-08).
  To do: a way to read the estimator's interpolated pose at a given time (the LERP crossing evaluated at the capture's
  timestamp, not only at the tick's `now`); in `render/hd_trio_render.py`, `_take_perception_frames`,
  `_set_view_inputs`, `_set_color_inputs` and `_run_flow` become one loop over each camera's perception frames since
  the last tick, oldest first: the image, the view cut at the window of the pose at that capture's time, the color,
  the motion and the bridge, with `same_tick`; `freeze_frame` (only the view and the color run) and the masks'
  last-kept rule move into the loop; the pose lines drawn on the view take the same window, so they sit on the image
  (Matthias, 2026-12-07); the fluid steps once per tick as now. The tests and HD_TRIO.md's render section follow.
  Checked by hd_trio's tests and -sim by eye: the motion's captures per second equal the camera's fps, the view
  steady, the lines on the player.

## C. The density's fade on the panel

Problem: each screen's density fades by its player's motion, 18 − motion² × 14 s (`AngleMotion` at
`RenderSettings.stage`, LERP, 0 to 1), handed to `MotionFadeFluid2DLayer.set_fade_time` each tick; the 18 and 14
are constants in the render (`FADE_TIME_STILL`, `FADE_TIME_RANGE`), so the panel neither shows nor sets them, while
the fluid card shows `density.fade_time` 0, which `MotionFadeFluid2D` never reads **(seen)**. Evaporation is 0 in
both flow settings files, so the motion fade is the only decay **(seen)**.

- **C1.** The fade's settings on the fluid card. To do: `MotionFadeFluid2DLayerSettings(render.Fluid2DLayerSettings)`
  in hd_trio's settings is `FlowSettings.fluid`; a block of its own holds `fade_time_still` (18 s, the density's fade
  to 1 % while the player stands still), `fade_time_moving` (4 s, at full motion) and `fade_time_used`, a
  `Field.DISPLAY` list of each screen's fade now (s), which the render writes each tick; the curve stays motion², said
  in the descriptions, and the motion stays `RenderSettings.stage`'s. Its `density` group is an hd_trio
  `DensitySettings` with `fade_time` hidden. `MotionFadeFluid2DLayer` reads the two fields where it uses them;
  `FADE_TIME_STILL` and `FADE_TIME_RANGE` go; `flow/umu.json` and `flow/studio.json`, HD_TRIO.md's sequencer section
  and the tests follow. `fade_time_used` is written when it changes by 0.1 s or more; if the panel cannot show a
  list, it is three DISPLAY floats, one per screen. The flow settings files get `fade_time_still` 18 and
  `fade_time_moving` 4, so the look does not change. Checked by hd_trio's tests and the panel at the app's start.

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
- Rely on running the real-time system for integration: A, the on-location camera test
- Remove obsolete pathways instead of leaving parallel legacy ones: B1
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it: C1
- Prefer the textbook unit for a quantity (seconds, meters, radians, pixels): C1
- A stage hands on its items in capture order: B2
