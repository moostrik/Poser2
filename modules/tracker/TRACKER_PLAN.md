# Tracker plan

**(seen)** is read in the code, **(deduction)** inferred.

## A. The PC tracks as the camera does: OC-SORT

The PC's tracker is another algorithm than the OAK4's, so the same boxes can give other players. In deep_flow -sim on
20261130-170746_DeepMeasurement, with the detector on every other frame, the box goes 0.45 → 0.185 → 0.476 wide at 15.14
s; its overlap with the prediction is 0.272, under `MIN_OVERLAP` 0.3, and the player comes back as a new one at 17.18 s
**(the first draft's run)**. For a still person of those widths the camera's filter predicts a box that overlaps the
0.476 one 0.59 to 0.77, ours 0.37 **(calculated)**.

The base is the authors' Python, noahcao/OC_SORT (numpy, MIT, 2021 Yifu Zhang; the notice goes with the code, and
filterpy's, which its `kalmanfilter.py` derives from, if code of that file is taken). What the camera chose comes from
depthai-core 3.12.2's `OCSTracker` (`ObjectTrackerImpl.cpp`, MIT): IoU 0.2, inertia 0.3941737, delta_t 1, birth 3, and a
track's life: NEW until its third match and REMOVED at its first miss, then TRACKED, LOST, REMOVED, with `age` counting
matches **(seen)**. Where depthai errs the original stands. A lost track ends by time, `LOST_TIME` 2 s. That the
firmware runs this source is being probed.

Limits: the filter steps once per detector run, not by capture time, and counts in pixels of one frame size, 640 x 512
in every app, the size the OAK4's tracker gets **(deduction)**. Both are the camera's. They reverse two decisions of
342edc6f (2026-11-25): a filter stepped by capture time, and `age` counting runs.

- A0. What the port is held against is not known. Try `ObjectTracker.setRunOnHost` of depthai 3.12.2 **(seen)** on the
  PC without a device, its detections with the image transformation the node asks for. List where depthai differs from
  the original, each a choice (kept) or an error (the original's): known are the parameters, the track's life, LAPJV's
  cost limit 0.01 and momentum used always, where the original matches one-to-one pairs directly (choices), the y step
  in the re-update and the history after a recovery (errors, **seen**). The list goes here. The baselines of A3 are run
  here, on the code before A1, deep_flow's detections saved. Check: the list, what `setRunOnHost` did, the baselines.
- A1. The PC tracks by other rules than the camera. `SortTracker.update` becomes OC-SORT: the filter with its re-update
  after a loss, round 1 (IoU and momentum), round 2 on the last detected box (LOST tracks too), and the life above. Its
  channels and tracklets stay, so `pick_players` and the apps do not change. `Detection` gets `scores`, which the
  detector hands on already **(seen: `person/detection.py`)**; a dropped run has none and is a miss, as an empty room is
  today and on the camera **(seen: `PersonDetector._drop`, `SortTracker`'s docstring)**, and the tests' own `Detection`
  gets the field. `age` by matches: the panel texts, `test_schedule.py` and `PanoramicTracker` are checked. Check, one
  commit with the code:
  - The same box sequences through it and through `setRunOnHost`, or the camera thread's probe log: the same ids,
    statuses, ages and boxes, but for the list of A0 (after a loss with vertical movement) and ties in the assignment.
  - A split like that of 15.14 s that fails on today's code; a still shrink does not **(seen)**, so if none is made by
    hand the boxes come from A0's baseline run.
  - The life tests, rewritten; a return at another height; two people who cross. The uncommitted tests of 2026-12-01 in
    `test_sort_tracker.py` are the start. Then every test in `modules/tracker/tests` and `test_schedule.py`, and
    pyright.
- A2. The name says SORT, the thing is OC-SORT. `SortTracker` becomes `OcSortTracker`, its file with it, with the
  `sort_trackers` variables and comments, in the four apps' `main.py`, `modules/tracker/__init__.py`, `inference.py`,
  the tests, `scripts/oak4_probe.py`, TRACKER.md, INFERENCE.md, RECORDING.md and INPUT_THREADS.md. CAMERA_PLAN.md's
  lines are the camera thread's. Check: the guard tests, an import of each app's main, pyright.
- A3. Only the app shows that a player stays one. About 1 minute each:
  - deep_flow -sim on that recording, `pose_producer` PC, the detector on every other frame (`interval` 2 `offset` 1,
    the crop 2, set in the run only), then on every frame (`interval` 1 `offset` 0): no split or swap; the player ends
    about 2 s after the exits at 40.5 s and 58.2 s and is born again at 43.9 s **(exits seen: images and boxes)**.
    Against A0's baseline.
  - white_space and hd_trio -sim, the PC detector on, set in the run only, before (A0) and after: the players found and
    ended, compared.
- A4. TRACKER.md describes another tracker. *The SORT tracker* says that the PC's is OC-SORT, with the camera's settings
  and the constants in a table, the two limits, and `age` as matches; the module docstring follows.

## Questions

- The panoramic tracker has its own gates (`reacquire_angle`, `same_cam_angle`) and does not use the picker. Whether
  it has the same gap is not looked at. For later.

## Open

- The next crop from the previous pose's keypoints: real-time top-down pose systems (MMPose's RTMPose pipeline) take
  a player's next crop from the last pose and run the detector only to find new or lost players **(deduction, not in
  our code)**. For later (Matthias, 2026-11-25).
- A better tracker, one that answers "a box at time t" for any reader. Box prediction stays: boxes are an estimate,
  and with a host detector they may come a frame late too; inference predicts them to the image's capture time
  anyway. The prediction lives in inference for now; when a better tracker answers "a box at time t", the predictor
  moves there (Matthias, 2026-11-25). A detector's tracker, on the camera or the host's SORT, keeps a filter only to
  associate and hands on the detected box **(seen: `sort_tracker.py`)**; every source's boxes come late, so
  inference's filter is the one estimate anyone reads. Recorded tracklets carry their frame's capture time and are
  played their recorded `tracklet_latency` after it, as live **(seen: `../recording/replay/camera.py`
  `_queue_recorded`, [RECORDING.md](../recording/RECORDING.md))**, so inference predicts them as it does live. For
  later (Matthias, 2026-11-25).
- depthai's `OCSTracker`, to report to Luxonis, later (Matthias, 2026-12-01). Both in `unfreeze`
  (`ObjectTrackerImpl.cpp`, 3.12.2): the re-update steps y the wrong way, `dy = (y1 - y2) / time_gap`, in `main` and in
  Postroggy/OC_SORT_CPP too **(seen)**; and after a recovery the newest box is erased from the filter's history
  in `main` and Postroggy's too **(seen)**.

## The rules it touches

- `CLAUDE.md` Composition and wiring: fix a problem where it is made, not where it shows
- `CLAUDE.md` Naming: name a concept by its textbook word
- `CLAUDE.md` Data pipeline: only the tracker ends a player
- `CLAUDE.md` Data pipeline: a stage treats a missing value the same whatever its cause
- `CLAUDE.md` API evolution: remove obsolete pathways instead of leaving parallel legacy ones
- `.claude/rules/tracking.md`: the camera pipeline stays fixed
