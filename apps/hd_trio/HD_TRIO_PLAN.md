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

## A. -sim at the recording's rate

1. **The root's `input_fps` from the recording in -sim.** Problem: `test_0`–`test_4` hold 23 fps (231 frames a 10 s
   clip, their headers `fps` 23.0), and everything shared from the root's `input_fps` (30) judges or times them as 30
   **(seen)**. In the 11:33 -sim log on `test_1`: camera health "video 23.0 fps of 30" (`replay.Camera`'s
   `requested_fps`, the shared `camera.requested_fps`), perception health detections, masks and perception frames
   "23 of 30" and poses "11.5 of 15" (the models and the perception frame join take `input_fps` in `main.py`)
   **(seen)**. It also times them: the interpolator caps a step at one input frame (`_max_dt` = 1/30) while frames
   come 43 ms apart, so the figure lags; `window_correlation` counts its windows as seconds × 30, so each lasts 1.3× its
   set time; the motion holds each capture gap to the expected 1/30 (`camera_frame_interval`, `flow.motion.fps`); the
   session's recorder writes its video at 30 (`video.fps` through the sequencer's `input_fps`) **(seen in code;
   effects deduction)**. Fix: in -sim `main.py` sets the root's `input_fps` to the recording's rate, from its headers'
   `fps`, before the settings are initialized, so everything shared from it follows; the replayed video cannot run at
   another rate, so this is the repair of a value that cannot work. One info line says it. Live is unchanged.
   HD_TRIO.md's -sim paragraph follows. Check: hd_trio tests and pyright; -sim on `test_1` shows no rate warning (his).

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
- Rely on running the real-time system for integration: the on-location camera test
