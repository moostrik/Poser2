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
that builds it, in the data's order (camera, perception, pose, flow, viewports, sequencer, render, inout), and updates the documents it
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
| view per frame (built) | -sim measured: the motion 30 captures/s of 30 on the cameras with a player; owed: -sim by eye (Matthias): the view steady, the center pose's lines on the player, the intro's window on LERP |
| density fade (built) | -sim: `fade_time_used` follows each screen's motion, 4 to 18 s; owed: the fluid card by eye (Matthias): `fade_time_still`, `fade_time_moving`, `fade_time_used`, no `density.fade_time` |

## B. The colors, each with its owner

Problem: one color picker, `render.ColorSettings` (`render.colors`: `player_0`..`player_7`, `pose_left`, `pose_right`,
`pose_center`, `history`), sits in the render tab of deep_flow, low_flow, hd_trio and white_space **(seen)**. Whenever it
is passed, a pose line takes its track's player color over its own `PoseLineLayerSettings.color` (`PoseLineLayer`,
`PoseDraw`), and the pose monitors always pass it, so every stage is drawn in one color **(seen)**. The plots take
`pose_left` and `pose_right`, `history`, or the player colors for per-track features (`FeaturePlot`) **(seen)**;
`pose_center` has no reader **(seen)**. deep_flow and low_flow run one player, so the eight colors only tint it
**(seen)**. hd_trio's three players' colors (one per camera) are `track_colors[cam_id]` of the render's picker, read by
the color stage (`TrackColorLayer`, `Foreground`, `Colorize`), the silhouette and the center pose (`_track_color`)
**(seen)**, while they belong to the flow's color system (Matthias, 2026-12-08).

- **B1.** The pose monitor in its own colors. To do: `PoseMonitorCompositor`, a general panel, takes no
  `ColorSettings`; its lines draw in the color of an optional `Callable[[], Color]` the app hands in, as
  `ViewPoseLayer` does, and in their own `color` (shown on the panel) without one, so two pose monitors on two stages
  differ; hd_trio hands in none yet (B3). The plots' `left`, `right` and `history` colors are fields of the plot's
  own settings (`DataLayerSettings`), `pose_center` goes; a per-track feature takes the players' colors from an
  optional `Callable[[], list[Color]]` the app hands in, the plot's own colors without them: hd_trio and white_space
  hand in their `render.colors`' player colors until B3 and B4. `FeatureFrameLayer`, `FeatureWindowLayer` and
  `FeaturePlot` follow, and white_space's calls; the plot colors and the lines' `color` go into the settings files that
  hold the pose monitors and plots: the viewports files of deep_flow, low_flow and hd_trio
  (`data/settings/viewports/`) and white_space's `setup/public.json` and `setup/studio.json` (`data`,
  `playhead_data`); RENDER.md's pose monitor section and the render tests follow.
- **B2.** The flow apps without a picker. To do: `render.colors` goes from deep_flow's and low_flow's settings and
  their pose monitors' calls; `setup/settings.json` of both and low_flow's `wave_test.json` lose `colors`.
- **B3.** hd_trio's players' colors in its color stage. To do: three `Color` fields on the flow tab's color card
  (`TrackColorLayerSettings`, `flow.color`; names to settle), one per camera's player, read where they are used by `TrackColorLayer`,
  `Foreground` and `Colorize`; the silhouette (`SimilaritySilhouetteLayer`, which takes a
  `Callable[[], list[Color]]` in place of `ColorSettings`), the center pose and the pose monitor's per-track plots
  get them from it as a callable, as the intro hands its `color`. Following a player's color is hd_trio's (Matthias,
  2026-12-08): hd_trio's pose monitor settings (`_PoseMonitorSettings`) get a switch (name to settle), by which
  hd_trio hands the monitor's lines the player's color from the card or their own `color`; `render.colors` goes from hd_trio; `flow/umu.json` and `flow/studio.json`
  get the three colors as `setup/umu.json` and `setup/studio.json` hold them now, and lose `colors`; HD_TRIO.md's
  render section follows.
- **B4.** `ColorSettings` is white_space's own. To do: white_space is then its only user; it moves into white_space's
  settings with the player colors and `history`; the module layers it reaches (`TrackerCompositor`,
  `PanoramaCompositor`, `PoseCompositor`, `PoseBoxDraw`, `PoseDraw`, `PoseLineLayer`) take the players' colors as a
  `Callable[[], list[Color]]` and a color of their own settings where they use `history`, since modules never import
  an app, so white_space's poses keep following their player's color (Matthias, 2026-12-08); `setup/public.json` and `setup/studio.json` of white_space keep their colors under the new group.

Checked by each app's tests, the render's and the guard tests; the apps started, each pose monitor's lines in its own
color, hd_trio's three players in their colors on the screens and the monitors, by eye (Matthias).

## C. The tabs in the data's order

Problem: hd_trio's tabs are camera, perception, pose, sequencer, session, flow, viewports, render, panel, inout
(`SetupSettings`) **(seen)**; the flow takes nothing from the sequencer, which steers the render (its states compose the
layers and set the cross-camera response) and whose end ends the session's recording **(seen)**.

- **C1.** The order camera, perception, pose, flow, viewports, sequencer, render, panel, inout, the session a card in
  the sequencer's tab, no tab of its own: the viewports right after the flow, as in deep_flow and low_flow, as few
  tabs as can be (Matthias, 2026-12-08), the sequencer before the render it steers. To do: `SetupSettings`' groups in
  that order and `session` a group of `SequencerGroup` after `intro`, its `input_fps` share (`video.fps`) going with
  it (`apps/hd_trio/settings.py`); `settings.setup.session` becomes `settings.setup.sequencer.session` in `main.py`
  and `tests/test_session_recorders.py`; `setup/umu.json` and `setup/studio.json` move their `session` into
  `sequencer`; HD_TRIO.md's sequencer section ("It has its tab after the pose", "Its tab follows the sequencer's")
  follows. Checked by hd_trio's tests and the app started on `umu.json` and on `studio.json`: the session's card, with
  its video, pose and osc cards, in the sequencer's tab, the log without settings warnings.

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
- Settings connect the user and a component, not two components: B1, B3
- `modules/` must never import app code: B4
