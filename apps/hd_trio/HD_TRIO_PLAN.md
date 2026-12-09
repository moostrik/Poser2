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
(camera, perception, pose, flow, sequencer, render, inout), and updates the documents it makes stale.

## A. Checks

In the studio, by eye (Matthias); each line checked leaves the plan.

1. Start on `umu.json` and on `studio.json`: a clean log; the sequencer tab holds the session's card with its video
   and osc cards; the flow tab's fluid card has no LUT and its fade times (`fade_time_still`, `fade_time_moving`,
   `fade_time_used`).
2. -sim: the fluid on the three screens, each in its player's flat color and fading with its own player; each
   stage's monitors in the viewports, `FINAL` after the fluid's; windows 1–3 black behind the monitors.
3. -sim, the view: still while the player stands still, no jitter, and it follows a step at once; the center pose's
   lines on the player; `VIEW_0`/`VIEW_1` show the view with the mask on the player; `COLOR_0`/`COLOR_1` the
   colorized player, its edge on the outline; no black rim on the silhouette.
4. -sim, the poses: each pose monitor's lines in its own color, the players in the flow card's colors; jitter at
   rest, `rest_speed`, `max_horizon` and the similarity follower; what is seen goes to the pose thread.
5. -sim, the intro: through WHITE_POSE to ENJOY_IN, the figure on every screen from the in to the out marker once,
   as the old one.
6. -sim, a session run to its end: the recording ends with it.
7. Live, three players: a new studio recording, which becomes the -sim default; that recording on -sim with
   `replay_masks` on shows its masks on `VIEW_0`/`VIEW_1` and the screens, RVM greyed on the perception tab.
8. Live, three players: two short recordings, at 30 and at 60 fps, played back at the same model rates; the rate
   that holds the render at 60 goes in `studio.json`.
9. white_space -sim: a recording, then its replay.
10. Copy the rebuilt `20261208-005437_intro_2` to umu's PC.

## B. Masks in -sim

1. **The masks' source per recording.** Problem: in -sim with `replay_masks` on, a recording without a
   `segmentation_masks` track (`intro_1`) gets no masks: `main.py` decides `replaying_masks` once at start from the
   settings alone, so RVM is not made (`PersonSegmenter` skipped, `pc.person_segmenter.set_inactive()`), and the
   perception frame join, made for `(Masks, Poses)`, waits on every moment for masks until `KEPT` (8) newer ones queue;
   the picture comes about 8 frames late and the poses, drawn on the render tick, look early (his -sim runs 10:37 and
   10:43 2026-12-09; the player warns "holds no segmentation_masks track" and turns its health amber) **(seen)**. Fix:
   -sim makes the perception as live: RVM, its crop in the `CropStep` and the join for `(Crops, Masks, Poses)`; the
   masks' replays (`TrackReplay`, `_on_replayed_masks`) stay. Each recording the player opens decides, from the
   tracks it holds (`Player.held`): with a masks track and `replay_masks` on, its masks go to the join and RVM does
   not run, its crop not cut; otherwise RVM runs. Picking another recording on the panel decides again, so
   `PerceptionGroup.replay_masks` becomes an editable field, no longer `Field.INIT`. RVM is stopped by the app, not
   by a setting: `set_inactive` only marks a group for the panel, read when a control is built
   (`BaseSettings.set_inactive`, `controls.py` `locked`), and `person_segmenter.enabled` is the user's, which with it
   off still sends empty masks to the join **(seen)**; so `CropStep` gets a switch for one crop's set (its callbacks
   not called, the crop not cut), which the decision sets. Cost: RVM's engine in GPU memory in every -sim run
   **(deduction)**. HD_TRIO.md's replay paragraph and RECORDING.md's masks replay line follow. Check: hd_trio tests,
   the crop step's tests and pyright; -sim on `intro_1` with `replay_masks` on: RVM's masks, poses in sync; a
   recording with masks replays them, RVM's light gray.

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
