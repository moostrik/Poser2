# Tracker plan

**(seen)** is read in the code, **(deduction)** inferred.

## Questions

- The panoramic tracker has its own gates (`reacquire_angle`, `same_cam_angle`) and does not use the player selection. Whether
  it has the same gap is not looked at. For later.
- Whether the panoramic tracker picks its players as the player selection (`perception/player_selection.py`) does: gates in screen fractions
  (height, feet near the bottom, x-range) and the oldest first. Its pick-up zone is in floor metres
  (`zone_min_radius` 1.5, `zone_max_radius` 3.5), derived from `camera_height` **(seen: `panoramic/settings.py`)**;
  in white_space floor metres gave players 2.5 m tall (Matthias, 2026-11-30). For later.

## Open

- The next crop from the previous pose's keypoints: real-time top-down pose systems (MMPose's RTMPose pipeline) take
  a player's next crop from the last pose and run the detector only to find new or lost players **(deduction, not in
  our code)**. For later (Matthias, 2026-11-25).
- A better tracker, one that answers "a box at time t" for any reader. Box prediction stays: boxes are an estimate,
  and with a host detector they may come a frame late too; perception predicts them to the image's capture time
  anyway. The prediction lives in perception for now; when a better tracker answers "a box at time t", the predictor
  moves there (Matthias, 2026-11-25). A detector's tracker, on the camera or the host's OC-SORT, keeps a filter only to
  associate and hands on the detected box **(seen: `oc_sort_tracker.py`)**; every source's boxes come late, so
  perception's filter is the one estimate anyone reads. Recorded tracklets carry their frame's capture time and are
  played their recorded `tracklet_latency` after it, as live **(seen: `../camera/replay/camera.py`
  `_queue_recorded`, [RECORDING.md](../recording/RECORDING.md))**, so perception predicts them as it does live. For
  later (Matthias, 2026-11-25).
- depthai's `OCSTracker`, to report to Luxonis, later (Matthias, 2026-12-01). Both in `unfreeze`
  (`ObjectTrackerImpl.cpp`, 3.12.2): the re-update steps y the wrong way, `dy = (y1 - y2) / time_gap`, in `main` and in
  Postroggy/OC_SORT_CPP too **(seen)**; and after a recovery the newest box is erased from the filter's history
  in `main` and Postroggy's too **(seen)**.
