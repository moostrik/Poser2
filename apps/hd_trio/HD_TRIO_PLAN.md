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

## A. The converter keeps the display order

1. **Each packet's pts kept apart from its dts on ffmpeg 9.1.** Problem: the v1 clips hold B-frames, each packet's
   pts apart from its dts (the first clip of `intro`: pts 0, 2048, 1024, … against dts −1024, −512, 0, …); the
   recordings converted on iAAi's ffmpeg 9.1 have pts = dts on every packet (`test_0`: 0, 1, 2, … 396) with the
   B-frames still in them (295 of 397, `has_b_frames` 2), so their frames play out of order and the reader logs
   "non monotonically increasing dts" at each end **(seen)**. `join_clips` in
   `apps/hd_trio/research/convert_recording.py` writes its `setts` expressions in frame units with `time_base=1/23`;
   9.1 evaluates them in the input time base and rescales the result to `time_base` (with `pts=PTS+1000` it gives
   (PTS+1000)·23/12288), so the 1–5 frame offset rounds to 0 **(seen)**. The older ffmpeg on HDgamma took them as in
   `time_base`, and its research conversions keep the order **(site fact, HD Gamma)**. The check compares the packets'
   data, not their timestamps, so it passed **(seen)**. Fix: the expressions in the input time base through `TB`:
   `dts=N/(23*TB)`, `pts=(N+(PTS-DTS)/DURATION)/(23*TB)`, `duration=1/(23*TB)`, the `STARTPTS`/`STARTDTS` terms
   likewise (on that clip the pts−dts offsets in frames come out 2, 5, 2, 0, 1, 5, 2, 0, the source's, and it
   decodes clean **(seen)**); the check also compares each packet's pts−dts offset, in frames, with the source's.
   Then `test_0`–`test_4` are converted again, the present ones to `test_video/old`. Until this is built HDgamma
   converts on its old ffmpeg only. HD Gamma, whose converter it is, told. Check: the research tests with a clip with
   B-frames; the converted `test_0`'s pts−dts offsets equal the source's (ffprobe).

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
