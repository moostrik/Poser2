# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`,
the capture match) is read by every app and by inference, recording, tracker and render. The backends are each one
kind of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow
and smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## D. The data pipeline: stages, order and drops

Held to CLAUDE.md's Data pipeline and Concurrency lines and the glossary's Pipelines (15c8ec9b, 1368ffc4). Only D11,
D12 and the camera's part of D15 are the camera package's; the rest is utils', inference's, tracker's, recording's and
pose's. This thread builds all of topic D, the other packages' steps included (Matthias, 2026-11-25).

A drop is a value a stage could not keep up with: its queue full, replaced by a newer one before it ran, past its
keep limit. A value not asked for gets no item and is no drop (`expect(asked=False)`, the crop step's `interval`).
A device's drops are counted where the host sees its streams meet. A missing pose is the tracked players' Frames with
NaN points and score 0.0; a missing image or depth is None. A join shows each item's latency.

deep_flow's data pipeline today **(seen: INPUT_THREADS.md, the code)**:
- Source: the camera, on depthai's callback thread, or the player in -sim.
- Uploader (`SerialUploader`): its own thread.
- Tracker: its own thread.
- Inference has no class or thread of its own: every app's pose spec puts the crop and the model in the pose
  pipeline's RAW stage (`AsyncStep(crops, poses)` in deep_flow, low_flow, white_space and hd_trio). The
  `TrackerFrameSource` thread makes a Frame per tracked player from the tracker's boxes and pushes it into RAW,
  which runs the box steps (`BBoxEuroSmoother`, `BBoxPredictor`) and the crop step (`CropExtractor`) on that thread;
  each model (`ModelWorker`) has its own thread, as it blocks.
- Pose pipeline: `_AsyncSplit`'s thread runs RAW's steps after the model, CLEAN and SMOOTH (7964e01a: so the model's
  thread is free for its next run). It is the pose pipeline's own thread, started halfway through RAW.
- Joins: `InferenceFrameSync`, and `RecordingSync` inside the recorder, each its own thread.
- Sinks: the board (the render pipeline's source), the recorder, OSC.

Nine classes hold their own thread and inbox, each written anew; `utils.Broadcast` and `utils.Waker` hold neither
**(seen)**:

| Class                | Inbox                                   | Drop policy                         | Apps                         |
|----------------------|-----------------------------------------|-------------------------------------|------------------------------|
| `SerialUploader`     | 2 per camera and kind                   | oldest dropped, counted             | deep_flow, low_flow, smile   |
| `BatchUploader`      | 2 sets                                  | oldest set dropped, counted         | hd_trio, white_space         |
| `CameraSync`         | 16 per camera                           | oldest dropped, counted             | hd_trio, white_space         |
| trackers             | unbounded                               | none                                | all but smile                |
| `TrackerFrameSource` | 2                                       | oldest dropped, counted             | all but smile                |
| `ModelWorker`        | a slot of one per key                   | the waiting one replaced, counted   | all                          |
| `_AsyncSplit`        | 4                                       | oldest dropped, counted             | all but smile                |
| `InferenceFrameSync` | 8 per stream and camera                 | oldest dropped, counted             | deep_flow, low_flow          |
| `RecordingSync`      | unbounded, 16 kept per part and camera  | none                                | all (the recorder)           |

None of them hands anything on for a drop **(seen)**.

Main line:

- D1. One stage class in `modules/utils`, the textbook SEDA stage (an active object): its own thread; an inbox
  bounded or unbounded, its size and key as the stage sets them; a newer item replacing the waiting one or the
  oldest dropped; its waiting items handed to its job one by one or all at once, as the stage sets it; the drop
  counted and handed on as missing in capture order (the stage says what its missing result is); start and stop; a
  failing item logged and the next taken; a warning of its drops at most once a second with the count since the
  last. A class holds a stage and hands it its job; it does not inherit it (composition). Apps: none yet. Test in
  `modules/utils/tests`: a full inbox drops or replaces and counts 1; the dropped item goes on as missing after the
  items before it; items go to the job one by one or as one batch, as set; a failing item does not stop the next;
  drops within one second give one warning with their sum, a second without one gives none.
- D2. One Kalman filter for a box, stepped by real time, in `modules/utils`, as two packages use it (D3, D4). It is
  replay's `_Kalman`, SORT's constant-velocity filter on a box as center, area and aspect ratio **(seen:
  `recording/replay/tracker.py`)**, which steps one frame per predict (`F[0,4] = 1`) **(seen)**; it becomes `predict(t)`
  with dt in seconds, F built from dt and Q scaled by it, and `update(box, t)` at the box's own capture time. Its cost:
  two noise values to tune, given by its owner: inference's settings for inference's filter (D3), the SORT tracker
  its own (D4); D2 holds no settings of its own. Apps: none yet. Test in `modules/utils/tests`: a box at constant speed is predicted to a
  later time within tolerance; half or twice the dt gives half or twice the motion.
- D3. Inference is one stage on that class, in `modules/inference`, in place of `TrackerFrameSource` and the
  `AsyncStep` in every app's pose spec: it takes the uploader's image set and the tracker's boxes, makes a Frame per
  tracked player, keeps one filter per player (D2), updated with each tracklet box at its own capture time, and
  predicts each box to the image's capture time (D8); it cuts the crops and submits them to the models (`ModelWorker`,
  an inner stage with its own thread, as it blocks). It hands on one stream per result in capture order, missing
  where it dropped: the crops with the box each was cut from, the poses, the masks. It runs its models in a per-app
  order, the data that needs the lowest latency first and YOLO, when host detection is on, last on the same uploaded
  image (D4), as its boxes serve the next image: they go to the SORT tracker (`modules/tracker`, D4), which hands them
  on for the next image. The filter's two noise values live in inference's settings, as inference's filter is the one
  anyone reads. The order is GPU order, by submission or stream priority, and whether ONNX Runtime and TensorRT honour
  a CUDA stream priority is checked at the step **(deduction)** (Matthias, 2026-11-25). Its name is decided at its
  step. The apps' pose specs and mains say RAW, CLEAN and SMOOTH run "on the model's thread", where they run on
  `_AsyncSplit`'s **(seen: deep_flow's `pose/pipeline.py`)**; they follow D3 and D5, as do INFERENCE.md,
  `modules/tracker/TRACKER.md`, `apps/white_space/docs/TRACKING.md` and INPUT_THREADS.md's thread table. Apps:
  deep_flow, low_flow, white_space, hd_trio. Test: an image set with boxes gives one item per stream and camera in
  capture order; a dropped one goes on as missing; a player's box is predicted to the image's capture time from its
  tracklets' times; each app's main imports and its -sim runs.
- D4. YOLO (`PersonDetector`) and the Kalman tracker (`BoxTracker`) leave `replay.Camera`, which wires both through
  its `PersonDetector` and `BoxTracker` Protocols today **(seen)**. It comes right after inference (D3), so YOLO goes
  straight in as one of inference's models, with no interim wiring. The tracker moves to `modules/tracker`, as it is a
  tracker and the later better tracker combines its association with the host tracker's players (Matthias,
  2026-11-25): SORT, a Hungarian assignment and a filter per track (D2) used only to associate, handing on the
  detected box **(seen: `recording/replay/tracker.py`)**. It runs where YOLO's result comes out, on that thread, with
  no thread of its own as it doesn't block, and hands its tracklets per camera to the host tracker. The -sim
  detector's silent drop (the newest image kept, nothing counted) **(seen)** ends here, as YOLO is one of inference's
  models on the stage class. Detected tracklets are stamped with the capture time of the image YOLO ran on, so the box filter's dt is right (D2, D3). A
  missing detection set (YOLO's drop, or any other cause) reaches SORT in capture order. With the age limit in
  seconds and the filter stepped by time, SORT treats no new data the same whatever its cause, a dropped YOLO run or
  a run that found no one: nothing matches at that moment, and a track ages only by time (Matthias, 2026-11-25). A
  track ends only by SORT's own age limit. Today SORT counts updates: `lost += 1` per unmatched update against
  `lost_frames` (60, "two seconds at 30 fps"), and `age += 1` per update for every track **(seen: `Tracker.update`,
  `LOST_FRAMES`)**; it has no hit streak, a track turning TRACKED on its first match **(seen)**. Both become time:
  LOST and REMOVED by seconds since the track's last detection, and `age` as seconds since its birth. `age` reaches
  the host tracker's `age_filter` as `device_age`, in frames, as the camera's own tracklets give it **(seen:
  `one_per_cam_tracker.py`, `tracklet.py`)**; its unit for host-detected tracks is settled at the step.
  `replay.Camera` stays the camera source for recordings, in `recording/replay`, and creates no data of its own: it
  hands on what the recording holds, frames, depth and the recorded tracklets, restamped to the app's own time (the
  stamp on the play clock), the tracklets at their recorded `tracklet_latency` after their frame, always, no longer
  only while no detector is on **(seen: `_queue_recorded`)**; it does not know what is used (Matthias, 2026-11-25).
  Today it also makes the tilt homography from the recorded tilt and the live offset, and the fps readings **(seen:
  `_clip_callback`, `_update_tilt`)**; whether those stay with it is settled at the step. Its tests: the tracker's move
  to `modules/tracker`, the camera's stay. Host detection is on or off by its own `enabled` (as
  `PersonDetector.enabled` is today **(seen)**); the camera's on-device YOLO is the camera's setting. An app combines
  them; the modules know nothing of each other's settings (Matthias, 2026-11-25). As `replay.Camera` then always hands
  on the recorded tracklets, an app with host detection on wires the detected tracklets to its tracker, not the
  recorded ones, so the tracker gets one source **(deduction)**. The four apps that pass a detector
  today keep host detection on in -sim, and smile keeps it off **(seen: their mains build `replay.Camera` with
  `person_detector` and `replay.Tracker()`, smile with `None, None`)**. Apps: all five, their -sim wiring and their
  camera settings: the `replay` switch in hd_trio and white_space, smile's `camera.replay` group. Test: -sim runs
  with boxes from host detection; a detected tracklet carries its image's capture time; a dropped run and an empty
  run leave the tracks the same; a track unmatched past the age limit in seconds ends; `replay.Camera` hands on a recorded
  tracklet its latency after its frame, whatever host detection's setting; with host detection on, the host tracker
  gets only the detected tracklets. RECORDING.md and replay's docs, INPUT_THREADS.md and TRACKER.md follow, and
  `.claude/rules/tracking.md` loses its line "Do not add motion models or per-frame assignment to a host tracker",
  obsolete (Rules it touches).
- D5. The pose pipeline is one stage on that class, from the models' output on: `_AsyncSplit` goes. What it can't
  take is several poses of the same player at once: its steps hold one state per player and take one pose per player
  per step **(deduction; to confirm in pose's filters at the step)**. So its slot holds one capture time, all players'
  poses of one moment, and a newer capture time replaces it; the replaced one is handed on as missing and counted
  (Matthias, 2026-11-25). Apps: deep_flow, low_flow, white_space, hd_trio (their
  `pose/pipeline.py` and `main.py`). INPUT_THREADS.md's thread table follows. Test in the pose pipeline tests: two
  capture times before the thread runs give one run and one missing, in order.
- D6. A join holds only items of one capture time, and every app's joins are built here. `InferenceFrameSync` puts
  an older result marked `synced=False` in its frames after a wait of `pose_wait` or `mask_wait` **(seen:
  `_frame`)**. Its frames hold only the items that must be one moment: image and depth in deep_flow, image and masks
  in low_flow, crop images, their masks and their poses in hd_trio (its render reads it in `apps/hd_trio/HD_TRIO_PLAN.md`
  topic B); white_space has none. It waits for each item
  it was asked for, until it comes, as missing or not, or a later item of that stream comes; a stage that stopped (a
  model's thread that died) holds a frame until `KEPT` pushes it out, the one bound on a wait. `synced`, the older
  stand-in, `pose_wait`, `mask_wait`, the deadline and its `Waker` wait go, with the `POSES_UNSYNCED` and
  `MASKS_UNSYNCED` series; `InferenceResult` gets a `missing` flag. deep_flow's join is built with `(Depth,)`, and
  `DeepFlowRender._run_inference_frame` takes the newest pose from the board at its tick in place of `frame[Poses]`.
  The panel shows `depth_latency`, `mask_latency` and `pose_latency` in ms, from the frame's capture to the item's
  arrival. `InferenceFrameSync` moves onto the stage class (D1) in this step. Apps: deep_flow, low_flow, hd_trio.
  Tests in `test_inference_frame_sync`: a frame waits for an asked item with no timer and goes out on it, missing or
  not, or once a later one came. INFERENCE.md, INPUT_THREADS.md's wait table, the settings files and hd_trio's main
  follow.
- D7. The other classes move onto the stage class, each keeping its inbox size and key: `SerialUploader`,
  `BatchUploader`, `CameraSync`, the two trackers, `ModelWorker` and `RecordingSync`. Apps: all.
  INPUT_THREADS.md's thread table and its "No camera sync" lines follow: `CameraSync` has no one-camera skip any
  more **(seen: `CameraSync._decide`)**. Test: each class's tests as they are, and each app's main imports.
- D8. One chain for every app; an app chooses only its joins (D6), its box prediction and what it reads as the
  latest. `BBoxEuroSmoother` and `BBoxPredictor` leave the RAW specs: the box is inference's filter (D3), on in
  deep_flow, low_flow and hd_trio, off in white_space as today **(seen: its spec has no box steps)**.
  `BBoxPredictor` fits center, width and height each on its own, so the aspect drifts, against the frames' image
  stamps, not the boxes' own times **(seen: `FeaturePredictor`, `TrackerFrameSource.process`)**. hd_trio's crop is no longer smoothed; its steady view is its render's, in
  `apps/hd_trio/HD_TRIO_PLAN.md` topic B. hd_trio's pose and segmentation
  run at the same interval, so every mask has its pose (Matthias, 2026-11-25): `pose_crop.interval` and
  `segmentation_crop.interval` (`CropExtractorSettings`, hd_trio's `settings.py`) are one value, 1 in both today as
  no settings file sets them **(seen)**. Apps: all four with poses. Test: each app's main imports and its -sim runs;
  in -sim, the crops still hold the player in deep_flow, low_flow and hd_trio.
- D9. Only the tracker ends a player. `TrackerFrameSource` leaves out a player whose latched box is older than
  `detection_timeout`, "so downstream filters reset for it" **(seen: `process`)**, ending it outside the tracker. In
  inference (D3) such a player goes on as missing until the tracker ends it. Apps: all four with poses. Test: a
  player whose box is past the timeout goes on with missing points, and is left out once the tracker drops it.

Then the remaining steps:

- D10. Joins are named so: `InferenceFrameSync` → `InferenceFrameJoin`, `RecordingSync` → `RecordingJoin`, their
  settings groups (`inference_frame_sync` and the recorder's) with them in the settings files, and `_Part` and
  `MissedParts` in item words (`MissedParts` goes in D13). `CameraSync` is no join: it syncs the cameras' items of one
  round, and keeps its name (Matthias, 2026-11-25). Apps: all. Test: the guard tests, the inference and recording
  tests, and an import of each app's main; every settings file loads without a warning.
- D11. The OAK4's depth: `dropped_depth` counts only depth that came before the lens was known **(seen)**. The OAK4
  camera also matches its video frames back against its depth by capture time, which both callbacks stamp
  (`capture_time`) **(seen)**; it holds no frame back and only counts: a video frame counts once a later depth has
  come, or once 2 newer video frames have, as depth trails its image by about one frame **(seen:
  `inference_frame_sync.py`, about 13 ms)**. The two callbacks reach it under a lock. Tracklets are read as the
  latest value, and the frames the device's detector skips show as `video_fps` against `tracker_fps` **(seen)**:
  `dropped_detections` and its `SequenceGaps` go. Apps: deep_flow, low_flow, smile (OAK4); white_space and hd_trio
  lose `dropped_detections`. Test in `test_drop_readings`: a video frame with no depth at its time, then a later
  depth, counts 1; a depth for every frame counts 0. CAMERA.md's tracklet bullet and OAK4.md's depth follow.
- D12. `KeypointJoin`, built for the on-device detector and pose chain that no app runs today **(seen: deep_flow and
  low_flow run `DETECTOR`)**, hands on a frame once both halves are in, so frame N+1 can go before N **(seen:
  `_complete`)**, and counts a frame aged out with either half in **(seen)**. It hands on in capture order: a
  completed frame waits for the ones before it. At the age-out it hands on that frame's result as missing; it counts
  only a frame whose tracklets came and whose keypoints did not, as one without tracklets lost them upstream. Apps:
  none running it. Tests in `test_keypoint_join`: frames completed out of order go out in order; a tracklets-only
  frame aged out counts 1 and goes out with missing keypoints; a keypoints-only one counts 0. OAK4.md's join
  paragraph follows.
- D13. `InferenceFrameSync` and `RecordingSync` count an item whose counterpart never came (`misses`,
  `missed_depth`, `missed_color`, `missed_tracklets`, `missed_poses`) **(seen)**: that was lost upstream. These five
  Fields and `MissedParts`' `at_start` go. `RecordingSync` throws away a color frame that waited past `KEPT` for its
  depth (`CaptureStream.add`, `_take_part`) **(seen)**; it writes it out without its depth instead, as `_release`
  writes a capture without tracklets or poses that did not come **(seen)**, so a recording loses nothing it got in
  full; a depth whose color frame never came is not written, as a capture needs its color frame, and is not counted,
  its color lost upstream. Apps: all (the recorder), deep_flow and low_flow (the inference join). Tests in `test_inference_frame_sync` and
  `test_recording_sync`: a counterpart that never came counts 0; a color frame past `KEPT` is written without its
  depth and counts 0. The `inference_frame_sync.py` docstring, `recorder.py`'s Field texts, RECORDING.md,
  `scripts/cadence_probe.py` and `scripts/pose_recording_probe.py` follow.
- D14. Drops outside the stage class: `PoseEstimator.submit` cuts players past `max_batch` and returns before
  `is_ready` without a count **(seen)**; they get counted and handed on as missing. The detector's drops are
  inference's (D4). `CropExtractor` drops nothing **(seen)**. Apps: all with poses (`PoseEstimator`). Test per
  case: a drop counts 1 and hands on one missing result at its capture time.
- D15. The cameras' drop counts warn as the stage class does (D1): `CameraHealth.update` logs the rise of every
  camera drop Field on its tick, at most once a second with the count since the last warning. smile gets a
  `CameraHealth`, so its OAK4's counts warn. The player's `dropped_frames` (`FrameHandOver`: a frame without its other
  stream, or older than one gone out) **(seen)** warns the same way; a source is no stage, as it has no inbox, and
  shares only the warning. Apps: all; smile's main. Test in `test_camera_health`: rises within one
  second give one warning with their sum; a second without one gives none. **(Matthias's choice, 2026-11-25)**

## Open

- Skipped poses and the pose smoothers. Under topic D a skipped pose goes on as NaN points; pose's own smoothers
  (`ArrayEuroSmooth`, `ArrayEmaSmooth`) restart a joint on a single NaN **(seen)**, and deep_flow and hd_trio have no
  point filler before them (white_space has one) **(seen)**, so each skip would make their points jump. A missing
  joint should not reset its smoothing, at least not directly (Matthias, 2026-11-25). For later; who fixes it is
  decided later.
- The next crop from the previous pose's keypoints: real-time top-down pose systems (MMPose's RTMPose pipeline) take
  a player's next crop from the last pose and run the detector only to find new or lost players **(deduction, not in
  our code)**. For later (Matthias, 2026-11-25).
- Box prediction stays: boxes are an estimate, and with a host detector they may come a frame late too; inference
  predicts them to the image's capture time anyway. The prediction lives in inference for now; when a better tracker
  answers "a box at time t", the predictor moves there (Matthias, 2026-11-25).
- A better tracker, one that answers "a box at time t" for any reader. A detector's tracker, on the camera or the
  host's SORT (D4), keeps a filter only to associate and hands on the detected box **(seen:
  `recording/replay/tracker.py`)**; every source's boxes come late, so inference's filter (D3) is the one estimate
  anyone reads. Recorded tracklets carry their frame's capture time and are played their recorded `tracklet_latency`
  after it, as live **(seen: `replay/camera.py` `_queue_recorded`, RECORDING.md)**, so inference predicts them as it
  does live. For later (Matthias, 2026-11-25).
- Host detection live for white_space and hd_trio: the app turns its `enabled` on and the OAK-D's on-device YOLO
  off. YOLO is inference's last model on the same uploaded image, and the SORT tracker in `modules/tracker` hands its
  boxes on for the next image (D3, D4), so the pose stage never waits for detection, and the image is uploaded once
  and cropped once. Boxes of the image's own capture time and possibly a higher frame rate, as the OAK-D's 23 fps is
  its detector's limit **(seen: CAMERA.md)**; the two tiers stay. The cost is GPU time per image per
  camera (not measured). Matthias's question, for later (Matthias, 2026-11-25).

- Capture times after now. On depthai 3.12.2 and Luxonis OS 1.49.1 none of thirteen opens had one, where one of seven
  had on 3.11 and 1.45.0 ([Capture time](oak4/OAK4.md#capture-time)) **(seen)**; thirteen is too few to call it gone
  **(deduction)**. `capture_time` warns once a run, so the apps' logs show whether it comes back.
- First opens that fail. Four of those thirteen opens failed their first try and got in on the backend's retry, 5 to
  37 s after the start **(seen)**; the probe read the device list from another process all along, which may have
  caused it **(deduction)**. The apps' logs show whether an app's open retries without such a reader.

- The OAK4 is to run standalone, as an OAK App **(site fact)**. Depth alignment then needs a home: `ImageAlign` is
  the only alignment on the camera and fattens near objects ([Depth](oak4/OAK4.md#depth)), and its firmware cannot be
  changed. The options are to keep sending raw depth with its `DepthAlignment` to a PC that runs `DepthAlign`, or to
  run the same reprojection as a host node on the camera's CPU, whose speed for 144,000 points a frame has not been
  measured. A Script node is too slow for it **(deduction)**. Nothing to do until the OAK App is planned; its first
  step then is that measurement.
- Feeding the OAK4 a recording, when an OAK4 app needs it; no OAK4 app is fed one, and depth is not fed back
  (Matthias, 2026-11-23 and 2026-11-24). One input node, its queue from `createInputQueue()`, as the frames source in
  place of `add_camera`'s (OAK4.md, The backend); `oak4.Camera(settings, cam_id, clips: ClipSource | None = None)`
  as the OAK-D's camera with clips, with no Neural Depth, no sensor controls and no IMU; the fed frame stamped with
  its recorded capture, as the OAK-D's. The Player is built with `nv12=True` in the OAK4 apps **(seen)**, so a clip
  frame needs no conversion, only its strides and planes. First a probe with the OAK4 attached, on Matthias's go: the
  crops and their keypoints land in the frame (an `ImgTransformation` made from the recorded lens and size, through
  `FrameCropper` and `remapPointTo`), a stamp set on the host frame comes back through `capture_time`, and 720p NV12
  sent at 60 fps holds the rate **(deduction, not run)**. deep_flow and low_flow's -sim plays its recording through
  `replay.Camera`, which hands on what the recording holds (D4).
- Upside-down camera. The warp treats `flip_v` as a pure mirror of the delivered frame, and the panoramic tracker
  turns a flipped camera's boxes over with `flip_v_roi` before reading rows (tracker B12, 208def79) **(seen)**. If
  `flip_v` is ever used for a camera mounted upside down, the warp's tilt (the OAK-D's `clip_warp_mesh` negates tilt
  and `lens_center_y` for `flip_v`) and the tracker's row model need a look **(deduction, untested; all cameras run
  `flip_v` off)**. The OAK4 flips by `flip_v` in its warp mesh (`add_warp`, tilt 0.0) and, for a color camera, on
  the host (`flip_v_on_host`) **(seen)**. Nothing to do until a camera is mounted upside down.

## Rules it touches

- A stage of the data pipeline has its own thread
- A stage inside it has its own thread only when it blocks or would hold up the others
- A stage hands on its items in capture order
- A stage that drops an item hands on its result as missing
- A stage treats a missing value the same whatever its cause
- Only the tracker ends a player
- A stage that drops an item shows the count to the user
- A stage that only needs the latest value, like the render, reads it at its own tick
- Inside a package, code that does the same is written once
- Fix a problem where it is made, not where it shows
- Prefer composition over inheritance for runtime assembly (D1)
- `.claude/rules/tracking.md`, "Do not add motion models or per-frame assignment to a host tracker": obsolete,
  removed in this build (D4), as the better tracker will hold one filter per player (Matthias, 2026-11-25)
- `.claude/rules/pose-processing.md`, "across the crossing and an async step the latest record is held": stale once
  D5 removes the async step; for the rules thread
