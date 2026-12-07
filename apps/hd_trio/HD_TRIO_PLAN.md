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

## A. Checks

| Step | Check |
|------|-------|
| each | hd_trio's tests and pyright; the app started |
| perception (built) | owed: 30 against 60 fps: intro_1 is recorded at 23 fps, so two short studio recordings, three players (Matthias), one at 30 and one at 60, each played back with the same model rates and read for the render's rate, the GPU time per frame and the drops per model; the rate that holds the render at 60 goes in the studio file, umu's measured on its machine at the on-location camera test. By eye (Matthias): the figure and the mask aligned on the screens |
| flow and render (built) | owed: -sim, the fluid on the three screens, each fading with its own player; each stage's monitors in the viewports; rough look only |
| view and color (built) | owed: the flow tab's fluid card without a LUT, the show through `flow.lut` as before, low_flow's through its new `flow.lut`, `SHOW` after the fluid's monitors in hd_trio's lists; the background color behind the monitors, windows 1–3 black (Matthias); -sim, the pose monitor on the centered view, on the player while the window turns, and low_flow's as before; the mask on `VIEW_0`/`VIEW_1` as RVM's, on the player; no black rim on the silhouette on the screens and on `SILHOUETTE`; the colorized player as before, its edge on the player's outline, on `COLOR_0`/`COLOR_1`; the centering and the silhouette as before; `VIEW_0`/`VIEW_1` show the view; `COLOR_0`/`COLOR_1` show the colorized player and the track color; `VIEW_POSE`, `SILHOUETTE` show the show's layers; each player's fluid in its flat track color, as today; the foreground's settings in the flow tab's color card, the silhouette's and the center pose's in the render tab; the colorized player's blend, now once per capture, by eye |
| recording | one new hd_trio recording through the rebuilt app at the studio, three players; it becomes the -sim default |
| pose (built) | owed: an old `.h5` recording plays in the intro; the similarity follower (750 ms to start) and the interpolator on each tick's time (`step` MEASURED) by eye; the new estimator by eye (Matthias): jitter at rest, `rest_speed`, `max_horizon`; what is seen goes to the pose thread, which tunes it. Then the fluid's look tuned for real |
| the settings' fields (built) | owed: the app started, its log without READWRITE warnings; a show run to its end ends the session's recording |
| centering (built) | owed: -sim: the view still while the player stands still, upright, no jitter in its position, scale and rotation, and the window follows a step at once, by eye (Matthias) |

## C. The word "show"

Problem: "show" names five things across the repository: hd_trio's sequencer and its states, the output picture
on the screens, a field choosing what a layer draws, smile's empty camera state, and in prose the installation's
run **(seen)**. Each gets its own word, everywhere it appears, settings files and documents included (Matthias,
2026-12-07). The verb in descriptions and comments ("shown", "shows"), the panel's own toggles (`show_time`,
`show_source`, `show_free`, `show_toggles`), `SHOW_INTERVAL` and ffprobe's `-show_entries` stay.

- **C1.** hd_trio's sequencer: `ShowSequencer` → `HdTrioSequencer`, `ShowSequencerSettings` →
  `HdTrioSequencerSettings`, `show_sequencer.py` → `hd_trio_sequencer.py`, `ShowState` → `HdTrioState`,
  `_SHOW_STATES`, `show_state` and `_on_show_state` after it, the tab `show` (`ShowGroup`) → `sequencer`
  (`SequencerGroup`), holding the card `states` (the sequencer's states, durations, loop and skip) and beside it
  `intro`, so its path is `setup.sequencer.states` (Matthias, 2026-12-07); `HDTrioRender` → `HdTrioRender`, as the app's other classes are written; `umu.json` and
  `studio.json`, the tests, HD_TRIO.md and this plan follow. `Sequencer`,
  `SequencerState` and `State` are `modules/sequencer`'s **(seen)**.
- **C2.** The picture the work puts on a screen: `Monitor.SHOW` → `Monitor.FINAL` in deep_flow, low_flow and hd_trio,
  `"SHOW"` → `"FINAL"` in their settings files (deep_flow's `settings.json`, low_flow's `settings.json` and
  `wave_test.json`, hd_trio's `umu.json` and `studio.json`); low_flow's `ShowDraw` and `show_draw.py` → `FinalDraw`
  and `final_draw.py`, its `ChainLayers.show` → `ChainLayers.final` (`render/chain.py`, `low_flow_render.py`);
  `fluid_layer.py`'s docstring, RENDER.md's "the show" and the test names (`test_every_monitor_but_the_show…`,
  `test_no_flow_stage_holds_a_monitor_or_the_show`, `modules/panel/tests/test_controls.py`) follow (Matthias,
  2026-12-07). It is one monitor per camera, which the output, viewport 0, can hold among others **(seen)**.
- **C3.** A layer's draw choices: `PerceptionMonitorSettings.show` → `view` (its enum is `PerceptionMonitorView`),
  its copies in low_flow's and hd_trio's settings with it; white_space's `show_overlap`, `show_center`,
  `show_all_observations` and smile's `show_camera` → `draw_overlap`, `draw_center`, `draw_all_observations`,
  `draw_camera`; their settings files follow.
- **C4.** smile's empty camera state: `SequenceType.CAMERA_SHOW` → `CAMERA_EMPTY`, beside `CAMERA_DETECT`; the
  credit layer's `SHOWN` → `CREDITED`; smile's README, SMILE.md and tests follow.
- **C5.** The prose: "the show" becomes what each place means: "the sequencer" (hd_trio), "the state machine"
  (white_space), "the final picture" (the screens), in the code's docstrings and descriptions and the documents; other threads' plans are theirs and stay.

C is checked by the import and guard tests and the tests of each app it touches; renames need no app run.

## D. The intro

The intro is a stretch of one camera's poses in a recording, played as a white figure on every screen in the intro
states (Matthias, 2026-12-07). Today it is two halves that do not know each other: main records it with a pose
recorder of its own into `.h5` over `record_start`..`record_end`, the render plays it over `INTRO_STATES`, two
definitions of one span with the same defaults **(seen)**. A new file holds only `record_track`'s figure, so
`source_track` must be matched by hand, and `_adopt_source_track` writes the user's setting when it does not
**(seen)**. The figure reaches the window and the pose layer through two duck-typed stand-ins, cast to the board and
to `ColorSettings` (`SequenceDataProxy`, `FixedColorProxy`), and main drives the intro recorder by firing its
settings buttons **(seen)**. Every session recording already holds each camera's poses beside its video (the
`poses` track, `PoseTrackCodec`) **(seen)**. D uses the session's recording and C's names.

- **D1.** umu's intro rebuilt. Problem: umu plays `intro_2`'s figure 0 from `.h5` **(seen)**, which D2 no longer
  reads; its video has no poses track, so it is rebuilt first. Its video is kept: `test_video/intro_2`, the same
  files as `data/intro/intro_2`, three cameras, version 1 clips, 720 × 720 at 23 fps, about 29 s **(seen)**; version
  1 has no time stamps and plays at the simulator's fps, which `input_fps` sets, 30 **(seen)**, so it would play
  about 30 % fast **(deduction)**. To do: before anything, the old intro plays `intro_2` with `source_track` 0 beside
  camera 0's clip, to confirm figure 0 is camera 0's player; a temporary copy of `umu.json` with `input_fps` 23 and
  the simulator on `test_video/intro_2`, thrown away after; one -sim run, recorded by the video recorder's own start,
  start to end (about 30 s); its folder copied into `data/intro`; the new `captures` read for 23 fps and the poses
  track for camera 0's player. The old folders (Matthias, 2026-12-07, the played figure kept): `intro`, `intro_1`,
  `intro_3`, `intro_4` and `intro_2`'s `.h5` files move to `data/intro/old`, untouched. `data/intro` is not in git
  (`*.mp4` in `.gitignore`) **(seen)**, so the rebuilt folder goes to umu's PC by hand. The studio's
  `20260826-002802_intro` has no video **(seen)**: the studio plays the rebuilt `intro_2` until Matthias records a
  new studio intro; no `.h5` converter.
- **D2.** An `Intro` class plays the intro. To do: `Intro` (`apps/hd_trio/intro.py`), built by main, holds a
  general `modules/recording` `Player` of its own (`PlayerSettings`: folder, refresh, start and stop to preview by
  hand, the `in_out` timeline, health, as the camera tab's simulator) and one `TrackReplay` of `cam_id`'s poses.
  The sequencer's state drives it: in the intro states it plays from the in marker, on leaving them it stops, and at the out marker it stops the player (its loop callback, `add_loop_callback`), so the figure plays from in to out once and is then gone (Matthias, 2026-12-07);
  `INTRO_STATES` is the one definition of those states. Its poses run through a second instance of hd_trio's pose
  stages, built on the same stage settings: an adapter on the `TrackReplay` is its `FrameSource`, it has its own
  `SimilarityResultHold`, which nothing feeds, and its own `PosePipelineSettings`, whose monitors only it writes; its
  LERP is updated at the render's tick, as the live one; its frames go to the intro's holder only, never to the
  board or the recorders. The figure's window is worked out once and its figure drawn on every screen; the render
  reads its newest frame at the tick. `ViewPoseLayer` takes a plain color, and the frames come through a class that
  meets `HasFrames`. The intro card sits beside `states` on the sequencer tab: the `Player` group (`video_path`
  `intro`), then `cam_id`, `color` and `pose`; the in and out markers are kept in the folder (`in_out.json`)
  **(seen)**. What goes: the intro's `PoseRecorder` and `_IntroRecorderSettings`, `arm_record`, `record_start`,
  `record_end`, `_on_show_state`'s recording part, `_submit_intro_frames`, `source_track` and
  `_adopt_source_track`, `IntroSequencePlayer` and its `.h5` loading, `SequenceDataProxy` and `FixedColorProxy`. The
  player decodes the recording's three videos while the intro plays, 720 × 720 at 23 fps **(seen)**, cheap
  **(deduction)**, and loads its chunk readers at its start **(seen)**. `umu.json` and `studio.json` point the
  intro card at the rebuilt `intro_2`, camera 0. A new test: the intro plays in the intro states, stops on leaving
  them and stops at the out marker. HD_TRIO.md's intro section follows.

D is checked by D1's run and reads, the new test and hd_trio's tests, and Matthias's eye on the figure against the
old one, as today's models found its poses.

## Open questions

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

## On location (later)

The refactored app goes to the site PC, which runs the old hd_trio until these pass (Matthias, 2026-12-06).

- **The camera test.** Problem: hd_trio's cameras on location (OAK-1 W, IMX378 at `P1080`) have not run the
  refactored camera code; its lens intrinsics are asked for the full sensor width while the mode reads the middle
  3840 of 4056 columns, so the focal is about 5 % short **(deduction)**; the fix is the camera plan's (its Open,
  [CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). To do at the first open: each unit's `lens:` line reads
  about 92°, a straight edge stays straight from side to side, the frame rate and drops per camera on the pinned bar
  hold over a show, and a live recording with `mirrored` on (a live frame comes with `flip_h` on, which a -sim clip
  does not) plays back by hand with its poses on the figure.
- **The security and system audit.** Problem: the site PC runs unattended for weeks and has not been checked
  since the old app was installed **(site fact)**. To do, written down per item in HD_TRIO.md's install section:
  Windows and driver updates held as smile's rig is (README, "New PC"); what starts at login; automatic login and
  the account it uses; remote access in use, its accounts and passwords; the firewall's open ports, only what the
  show needs (OSC to Max, Art-Net) on the show network; the antivirus's exclusions; power and sleep settings; the
  clock's time source; disk space and where the logs and recordings grow; the installed Poser2 commit and venv.

## The rules it touches

- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`)
- Rely on running the real-time system for integration: A, D1, the on-location camera test
- Settings connect the user and a component, not two components: B1, D2
- Remove obsolete pathways instead of leaving parallel legacy ones: B2, B3, B4, D2
