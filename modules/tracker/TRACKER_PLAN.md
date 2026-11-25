# Tracker plan

**(seen)** is read in the code, **(deduction)** inferred.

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
