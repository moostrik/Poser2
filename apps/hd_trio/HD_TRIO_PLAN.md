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

## A. One converter

1. **One converter of the old layouts into today's.** Problem: two converters write today's layout:
   `scripts/convert_recording.py` (layout 3: a chunk's `.mkv`, or its `.mp4` with `.jsonl` lines beside it) and
   `apps/hd_trio/research/convert_recording.py` (layout 1: 10 s `C_` clips with a `pose_<chunk>.h5`) **(seen)**.
   The second's `join_clips` writes its `setts` expressions in frame units with `time_base=1/23`; ffmpeg 9.1 evaluates
   them in the input time base and rescales the result, so the 1–5 frame pts−dts offset of a B-frame clip rounds to 0
   and `test_0`–`test_4`, converted on iAAi's 9.1, have pts = dts and play their frames out of order **(seen)**; its
   check compares the packets' data only, so it passed **(seen)**. The older ffmpeg on HDgamma took them as in
   `time_base` **(site fact, HD Gamma)**. To do: one converter, split by what each part knows (Video and Camera's
   answer: `modules/recording` knows no track kinds, and the readers need the producers' codecs and h5py): the
   machinery that knows no layout in `modules/recording` (the writer of today's layout, the stream copy, the timestamp
   rewrite, the packet check); the layout-3 reader in `scripts/`; hd_trio's layout-1 reader in `apps/hd_trio/research`;
   `scripts/convert_recording.py` the entry point. The machinery:
   one timestamp rewrite right on old and new ffmpeg, its expressions in the input time base through
   `TB` (`dts=N/(23*TB)`, `pts=(N+(PTS-DTS)/DURATION)/(23*TB)`, `duration=1/(23*TB)`, the `STARTPTS`/`STARTDTS` terms
   likewise; on `intro`'s first clip the offsets come out the source's and it decodes clean **(seen)**); one packet
   check that compares each packet's data and its pts and dts. The offline pass (poses, masks) stays in
   `apps/hd_trio/research` and calls it; the research converter's conversion goes. Built once HDgamma's running
   conversion has ended (about 17:35), and before or with the camera plan's recording format changes, which run
   through it ([CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). Then `test_0`–`test_4` are converted again from `test_video/old/v1` (`intro` to `test_0`,
   `intro_1`–`intro_4` to `test_1`–`test_4`, with their `in_out.json`), the present ones to `test_video/old`.
   RECORDING.md, RESEARCH.md and RESEARCH_DATA.md follow. Check: both old layouts convert identical in bytes and
   timestamps to today's output on the old ffmpeg, and the same on 9.1, on one research recording and one layout-3
   recording; the recording and research tests and pyright.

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
