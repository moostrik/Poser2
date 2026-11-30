# Tracker plan

**(seen)** is read in the code, **(deduction)** inferred.

## A. SORT also matches a new box against each track's last detected box

One bad box splits a person into two tracks and ends the player. `SortTracker.update` matches a box only against each
track's predicted box, and a pair that overlaps less than `MIN_OVERLAP` 0.3 is no match, so the box becomes a new track
**(seen: `sort_tracker.py`)**. The filter takes nearly the whole of each box (`JITTER` 0.005 of its size) and carries a
size change on as a speed **(seen: `BoxKalmanFilter.update`)**. In deep_flow -sim on 20261130-170746_DeepMeasurement,
with the person detector on every other frame, YOLO's box shrinks for one run at 15.14 s, 0.45 → 0.185 → 0.476 wide; the
0.476 box overlaps the prediction 0.272 and opens a second track on the same person. deep_flow's one slot stays with the
old LOST track for the 2 s lost time, and the person is a new player at 17.18 s **(seen)**. The 0.476 box overlaps the
last detected one, 0.185 wide, 0.38 **(calculated from that run's boxes, the first draft's)**, so it matches with a
margin of 0.08. The recorded boxes are the camera's tracker's and have no such box at 15.14 s; with them on every frame
the worst overlap with the prediction is 0.358, at 58.18 s, where the overlap with the last box is 0.392, and on every
other frame 0.316 and 0.305 **(calculated)**, so a split can happen at any rate, and the last box is not always a
better match. OC-SORT's observation-centric recovery (OCR) is this second match; the OAK4's
`ObjectTracker` is inspired by OC-SORT (Luxonis's v3 documentation), so the PC's tracker comes in line with it; whether
the firmware has this second match is not known. `pick_players` stays as it is.

- A1. `SortTracker.update` matches in two rounds. Round 1 is today's. Round 2 takes the tracks and the boxes round 1
  left: the overlap of each track's last detected box with each box, `assign` on it, the same `MIN_OVERLAP`. A pair
  found there is matched as in round 1, the filter update included. Nothing is added to a track: `_Tracked.box` is
  already its last detected box, set at each match, and a LOST track keeps it **(seen)**. Round 2 runs when both sides
  have something left, so a run in which round 1 matches all costs nothing. The matching of a round is one function,
  called twice with its boxes. Round 1 comes first, so a pair it finds is never taken by round 2 **(deduction)**. Two of
  OC-SORT's parts are left out: the momentum cost and the re-update, which rewrites the filter along a straight line
  after a loss **(deduction: not needed for this split)**.
  - Age: no change; `age` counts runs either way, and the track keeps its own, where today the split's new track
    starts at 1 **(seen)**.
  - LOST: a track matched in round 2 is TRACKED in that run, so the split's LOST run does not happen. A track that is
    LOST can come back on its last box as well as on its prediction, for the lost time (`LOST_TIME`, 2 s), as in OC-SORT (Matthias, 2026-11-30) **(deduction)**. The
    `lost_time` test stays after the matching and REMOVED tracks are still dropped before it, as today **(seen)**.
  - Filter: after the recovery it holds the jump back up as a speed; the next box may miss its prediction, and round 2
    catches it on the last box too **(deduction)**.
  - Check: `test_sort_tracker.py`. A box 0.45 wide, shrunk to 0.185 for one run, then 0.476, at 25 runs a second: one
    track, the same id, no LOST run, and `age` going on; it has to fail on
    today's code first, or the box positions are changed until it does. Two people standing apart, the one
    shrinking and recovering, stay two tracks with their ids. A box that overlaps neither the prediction nor the last
    box is a new track. Then every other test in `modules/tracker/tests`.
- A2. Check in the app: deep_flow -sim on 20261130-170746_DeepMeasurement, `pose_producer` PC, about 1 minute each:
  first the person detector `interval` 2 `offset` 1 and the crop `interval` 2, set in the run only, then the
  detector `interval` 1 `offset` 0, the crop still 2 (detection every frame). In both: no split or swap at any time.
  The person walks out of the frame at about 40.5 s (the box on its edge, then the room empty), back in at 43.9 s, and
  out behind the black column at 58.2 s **(seen: the recording's images and boxes)**, so the player is born at about
  6 s, ends 2 s after 40.5 s, is born again at 43.9 s and ends 2 s after 58.2 s; nothing ends at 15 s.
  This is a -sim run of the app and waits for the go.
- A3. TRACKER.md, *The SORT tracker*: the sentence "matches each run's boxes to its tracks with a Hungarian assignment
  on their overlap (at least `MIN_OVERLAP`, SORT's 0.3)" gains the second match, on the last detected box; the module
  docstring of `sort_tracker.py` says it too.

## Questions

- The panoramic tracker has its own gates (`reacquire_angle`, `same_cam_angle`) and does not use the picker. Whether
  it has the same gap is not looked at.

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

## The rules it touches

- `CLAUDE.md` Composition and wiring: fix a problem where it is made, not where it shows
- `CLAUDE.md` Packages: inside a package, code that does the same is written once
- `CLAUDE.md` Data pipeline: only the tracker ends a player
- `.claude/rules/tracking.md`: the camera pipeline stays fixed; SORT runs on the PC
- `.claude/rules/tracking.md`: break ties by an id handed out in order, never by a timestamp
