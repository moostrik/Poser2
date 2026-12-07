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

## A. The settings' fields

- **A1.** The fields with no reader go. Today `PerceptionGroup.max_players`, `OakGroup.num_cams` and
  `SessionGroup.num_cams` are shared in and read by nothing **(seen)**; `max_players` and `num_cams` stay once, at
  the root.
- **A2.** The last four `Field.READWRITE` fields become plain settings: their `access` marking goes, so they are
  `EDIT`, the default (Matthias, 2026-12-07). `ArtNetBarsSettings.bar` is written only by the user, in the panel
  **(seen)**. The app's writes to `SessionGroup.name` (the OSC `/group/id` from the user's controller),
  `IntroSequenceSettings.source_track` (repaired when the recording lacks its track) and `arm_record` (cleared when
  its recording stops) **(seen)** are the kinds a user's setting allows, following the user's own act or a repair,
  so none gets a `DISPLAY` twin.
- **A3.** The render takes its counts by its constructor. Today `RenderSettings.num_cams` and `max_players` are
  hidden `INIT` copies shared from the root, and `HDTrioRender.__init__` reads its counts from them **(seen)**; counts
  known at startup come through constructors. main hands `num_cams` and `max_players` to `HDTrioRender`, and the
  two fields go.
- **A4.** `PoseGroup.output_frequency` goes. Today it only passes its value on to `lerp.interpolator.output_frequency`
  **(seen)**, which on step `MEASURED` is not read: it sets only the `FIXED` grid **(seen)**. The interpolator's own
  field stays in its card.
- **A5.** `SessionGroup.fps` goes. Today it is a hidden `INIT` copy of `input_fps` that only passes it on to
  `video.fps` **(seen)**. The root shares `input_fps` to `session.video.fps` itself.
- **A6.** The show's end reaches main by a callback. Today, when the show runs out, the sequencer fires its own
  `stop` (`show_sequencer.py`), which the shared start and stop carry to `session.stop` and the session's recorders
  **(seen)**: one component drives another through the settings. A `Recorder` ends a recording only by its stop
  button today: `_on_stop` is private and `stop()` is its teardown **(seen)**. `Recorder` (`modules/recording`), a general
  class, gets a public `start()` and `end()`, which its start and stop buttons call too (Matthias, 2026-12-07). The sequencer hands its end to main by
  `add_end_callback`; main calls the video recorder's `end()` there, and the pose recorder follows by
  `connect_recorders`. The shared start and stop then carry only the user's presses. Checked by
  `test_show_sequencer.py` on the callback and a test in `test_session_recorders.py` that the show's end ends the
  session's recording; HD_TRIO.md's show section and the `ShowSequencer` docstring follow.

## B. Checks

| Step | Check |
|------|-------|
| each | hd_trio's tests and pyright; the app started |
| perception (built) | owed: 30 against 60 fps: intro_1 is recorded at 23 fps, so two short studio recordings, three players (Matthias), one at 30 and one at 60, each played back with the same model rates and read for the render's rate, the GPU time per frame and the drops per model; the rate that holds the render at 60 goes in the studio file, umu's measured on its machine at C1. By eye (Matthias): the figure and the mask aligned on the screens |
| flow and render (built) | owed: -sim, the fluid on the three screens, each fading with its own player; each stage's monitors in the viewports; rough look only |
| view and color (built) | owed: the flow tab's fluid card without a LUT, the show through `flow.lut` as before, low_flow's through its new `flow.lut`, `SHOW` after the fluid's monitors in hd_trio's lists; the background color behind the monitors, windows 1–3 black (Matthias); -sim, the pose monitor on the centered view, on the player while the window turns, and low_flow's as before; the mask on `VIEW_0`/`VIEW_1` as RVM's, on the player; no black rim on the silhouette on the screens and on `SILHOUETTE`; the colorized player as before, its edge on the player's outline, on `COLOR_0`/`COLOR_1`; the centering and the silhouette as before; `VIEW_0`/`VIEW_1` show the view; `COLOR_0`/`COLOR_1` show the colorized player and the track color; `VIEW_POSE`, `SILHOUETTE` show the show's layers; each player's fluid in its flat track color, as today; the foreground's settings in the flow tab's color card, the silhouette's and the center pose's in the render tab; the colorized player's blend, now once per capture, by eye |
| A    | one new hd_trio recording through the rebuilt app at the studio, three players; it becomes the -sim default |
| pose (built) | owed: an old `.h5` recording plays in the intro; the similarity follower (750 ms to start) and the interpolator on each tick's time (`step` MEASURED) by eye; the new estimator by eye (Matthias): jitter at rest, `rest_speed`, `max_horizon`; what is seen goes to the pose thread, which tunes it. Then the fluid's look tuned for real |
| centering (built) | owed: -sim: the view still while the player stands still, upright, no jitter in its position, scale and rotation, and the window follows a step at once, by eye (Matthias) |

## C. The install on location

The refactored app goes to the site PC, which runs the old hd_trio until these pass (Matthias, 2026-12-06).

- **C1.** The camera test. Problem: hd_trio's cameras on location (OAK-1 W, IMX378 at `P1080`) have not run the
  refactored camera code; its lens intrinsics are asked for the full sensor width while the mode reads the middle
  3840 of 4056 columns, so the focal is about 5 % short **(deduction)**; the fix is the camera plan's (its Open,
  [CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). To do at the first open: each unit's `lens:` line reads
  about 92°, a straight edge stays straight from side to side, the frame rate and drops per camera on the pinned bar
  hold over a show, and a live recording with `mirrored` on (a live frame comes with `flip_h` on, which a -sim clip
  does not) plays back by hand with its poses on the figure.
- **C2.** The security and system audit. Problem: the site PC runs unattended for weeks and has not been checked
  since the old app was installed **(site fact)**. To do, written down per item in HD_TRIO.md's install section:
  Windows and driver updates held as smile's rig is (README, "New PC"); what starts at login; automatic login and
  the account it uses; remote access in use, its accounts and passwords; the firewall's open ports, only what the
  show needs (OSC to Max, Art-Net) on the show network; the antivirus's exclusions; power and sleep settings; the
  clock's time source; disk space and where the logs and recordings grow; the installed Poser2 commit and venv.

## Open questions

- The intro figure's recording and playing, as a whole (Matthias, 2026-12-07: it is wonky). Today the user arms
  `arm_record`; the next show records the `record_track` camera's player from `record_start` to `record_end` into a
  new folder, and main clears the arm when that recording stops; the arm is not saved **(seen)**. The player plays
  `source_track` of the chosen folder and switches it to the recording's lowest track when the recording lacks it
  (`_adopt_source_track`); the user keeps `record_track` and `source_track` in step by hand **(seen)**. The recorder
  writes one track (`_submit_intro_frames`), but of the six folders in `data/intro` five hold two or three tracks:
  `intro` 0, 1, 2; `intro_1` to `intro_4` 0, 1; only `20260826-002802_intro` holds one, 1 **(seen)**. umu plays
  `intro_2` (track 0), studio `20260826-002802_intro` (track 1) **(seen)**. `record_track` is needed: it picks the
  camera whose player is the performer, the site's choice, which nothing in the code derives **(seen)**. Open, to be
  looked at as a whole: the track choice (`source_track`, `record_track` and the repair), the multi-track folders
  and the one-shot `arm_record`. Nothing is decided and no folder is touched.
- The stage the view follows. The window reads the pose's points in the image at the stage the show hands: LERP
  from WELCOME_IN to PRACTICE, SMOOTH from ENJOY_IN on (`set_geometry_stage`), or the user's `stage` before
  the show hands one **(seen)**. SMOOTH changes only when a pose comes, every other frame, so the window steps at
  15 per second there, where LERP moves every tick **(deduction)**. Does every state follow LERP, and do `stage` and
  `stage_used` go?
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

- Settings connect the user and a component, not two components: A2, A6
- Pass collaborators and fixed structure (counts known at startup) through constructors: A3
- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`)
- Rely on running the real-time system for integration: B, C1
