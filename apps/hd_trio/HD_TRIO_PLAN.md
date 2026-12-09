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

## A. -sim runs the whole pipeline

1. **-sim plays only the video.** Problem: hd_trio's -sim is to run as live, the cameras' video through the whole
   pipeline (his word, 2026-12-09); with `PerceptionGroup.replay_masks` on it plays the recorded masks instead and
   leaves RVM out (`main.py` `replaying_masks`: `pc.person_segmenter.set_inactive()`, the `CropStep` without the
   segmentation's crop, the join for `(Masks, Poses)`, `masks_replays` and `_on_replayed_masks`, the masks' headers in
   the player's `played`) **(seen)**. That is the only recorded data -sim takes: the replay cameras play no tracklets
   (`replay.Camera` gets no tracklet codec), no poses are replayed, and the OAK-D fed by clips (`camera.replay` off)
   gets only the video too **(seen)**; the intro's recorded poses are the intro figure, not the simulator, and stay.
   To do: `replay_masks` and its path go from hd_trio, so -sim always makes RVM and runs the live perception; the player
   plays the camera's tracks only. The simulator's health then warns of a missing video only: the player judges a
   recording by the tracks the app hands it to play (`Player(..., played)`, its `needs`, `_compare`), in every app,
   so a recording without masks, tracklets or poses is green **(seen)**. The camera's tracks are the color and
   its `readings` (per frame the camera's tilt, roll, exposure and ISO, `FrameReadings`), and the converted recordings
   (`test_0`–`test_4`) hold no readings, so they still turn the health amber **(seen)**; the readings are what the
   camera says of itself, not the pipeline's input, so the player plays them when a recording holds them and judges a
   recording by its color alone. The player reads only the tracks the app hands it (`ChunkReaders`, `needs`)
   **(seen)**, so it gains a second list, the tracks it plays when a recording holds them and does not judge
   (`Player(..., optional=...)`, empty by default, so no other app changes); hd_trio hands it the readings there.
   Video and Camera (owner of `modules/recording`) told. The rest of the shared code stays as it is: low_flow replays
   masks and poses with the same `TrackReplay` and `SegmentationMasksTrackCodec` **(seen)**. `replay_masks` leaves `umu.json` and `studio.json`;
   HD_TRIO.md's -sim paragraph and RECORDING.md's player section follow. Check: hd_trio and recording tests (a
   recording without its optional track green, with it played) and pyright.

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
