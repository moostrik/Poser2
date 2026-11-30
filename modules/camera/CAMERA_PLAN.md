# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by inference, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. One timeout for a lost player

Two settings end the posing of a lost player: the PC's crop step stops at `inference.detection_timeout`, the camera's
crop Script at the tracker's `lost_timeout`. In the flow apps both are 2.0 s, so the second adds nothing and can only make
the two ways differ; white_space poses until 1.0 s and ends a player at 2.0 s, on purpose; hd_trio has 2.0 s for both
**(seen)**. Under them lies a third time, the device tracker's: a track ends 2.0 s after its last match on the PC
(`LOST_TIME`) and after 120 frames, 2.4 s at 50 fps, on the OAK4 (depthai's default, as `setTrackletMaxLifespan` is not
called) **(seen)**. A REMOVED ends the player in every way, whatever `lost_timeout` says **(seen)**.

- **A0.** A failed run is handed on as missing, by every stage; A1 needs it. Problem: `Stage` logs an item whose job
  raises and sends nothing (`_call`), so what waits for it gets no message: a detector that keeps failing never ticks the
  tracker, and a pose or a mask is missing without a word **(seen)**. To do:
  - `Stage` hands each item of a job or batch that raised to `drop`, in its place, and counts it as dropped. A `drop`
    that raises is logged, and the next item is taken.
  - A run that failed halfway sends nothing twice: a job sends last, once all of its items are made. `Broadcast` catches a
    failing callback, so nothing raises after the first send. What does not do so today **(seen)**:
    - `FaceDetector` sends camera by camera, skips one that fails itself, and has no `_drop`: it makes every frame first
      and sends them then, with a `_drop` that sends no faces.
    - The wait for the stream (`_finish` and the same wait in `BatchUploader` and `CropExtractor`) comes after the first
      callbacks and can raise: it is caught and logged there, and the finished callbacks get the item as dropped.
    - `Inference` counts its set before the job is done, so its `drop` would count it again: it counts it last.
    - `SerialUploader._dropped` sends nothing for tracklets: an empty message, as `BatchUploader`'s.
  - `CameraSync`, `InferenceFrameJoin` and the pose pipeline's frame stage run the same code again in their `drop`, after
    a failed job may have changed their state; that it does no harm is a **(deduction)**, so each has a test.
  - The joins without a `drop` (`CameraPoses`, `CameraCropJoin`, `RecordingJoin`) and the trackers stay: a later item
    says that one never comes **(deduction)**. A failed setup still ends its stage.
  - `dropped`'s descriptions that say why ("replaced by a newer one") name the failed ones too; the docstring of `Stage`
    and [INFERENCE.md](../inference/INFERENCE.md#the-model-workers) follow.

  Check: tests. `Stage`: a job and a batch that raise, in place and counted; `drop` raising. Per user above: a failure
  before the first send gives one result, missing; one after it gives no second. The tracker ticks on a failed detector run.
- **A1.** The flow apps have one timeout: both ways crop a lost player until the tracker ends it (`tracker.lost_timeout`).
  To do:
  - `InferenceSettings` is no longer a `FreshnessSettings`; `BoxPredictionInferenceSettings` still is, through
    `BoxPredictionSettings`, so `detection_timeout` is in the settings white_space and hd_trio use, at its place and value.
  - `Inference.frames` judges the age only with those settings, as `_box` does its prediction, and passes `expired` to
    `_frame`; without them it is False.
  - `TestDetectionTimeout` stays (it runs on `BoxPredictionInferenceSettings`); a new test: with `InferenceSettings` a
    stale box is still cropped until the tracker ends the player.
  - The texts follow: the docstrings of `inference.py`, `_frame` and `CropExtractor._cut`,
    [INFERENCE.md](../inference/INFERENCE.md#the-inference-stage) and [TRACKER.md](../tracker/TRACKER.md).
  - `detection_timeout` leaves deep_flow's `studio.json` and low_flow's `studio.json` and `camera.json`.

  Check: low_flow fed 20261130-170446_LowMeasure with `lost_timeout` 1.5, at `CAMERA` and at `PC`: the poses with points
  stop 1.5 s after the last detection, each way counted from its own. The run takes the stamps from the tracklet and
  the pose set callbacks, and sets 1.5 in the run only, never in a settings file. The recording holds one such loss, 3.4 s from
  24.2 s on **(seen: its tracklets)**.
- **A2.** One lost time for the device's tracks, 2.0 s (Matthias, 2026-11-30). To do:
  - It is built after [TRACKER_PLAN.md](../tracker/TRACKER_PLAN.md) A, so the PC's tracker is `OcSortTracker`. `LOST_TIME`,
    in its file, is the one constant, exported by `modules/tracker`; OC-SORT uses it in seconds, as now.
  - The OAK4's `add_tracker` takes the camera's `fps`, as its detector runs on every frame, and sets
    `setTrackletMaxLifespan(round(LOST_TIME * fps))`: depthai counts the tracker's messages, one per detector run, and
    removes a track when its count passes this **(seen: depthai-core v3.12.2, `ObjectTrackerImpl.cpp`)**; 100 at 50 fps,
    50 at 25. The PC detector's `interval` has no part in it. With a test. The OAK-D's depthai 2 has no such call, so it stays.
  - `lost_timeout`'s panel range ends at `LOST_TIME` in `PerCamTrackerSettings` (Matthias); no settings file is above it
    **(seen)**.
  - [TRACKER.md](../tracker/TRACKER.md) and [OAK4.md](oak4/OAK4.md#pose-chains) follow.

  Check: low_flow fed LowMeasure at `CAMERA`, the frames and the seconds from the last detection to REMOVED in the
  device's tracklets, with 100 and with 50 set: depthai counts the tracker's messages, so a dropped detector
  run makes the time longer **(seen)**; that the firmware runs this source is a **(deduction)**. The recording's 3.4 s loss is long enough for both **(seen)**.

## B. deep_flow's poses on the camera, with depth on

deep_flow poses on the PC only: its `pose_producer` has `PC` and `RECORDED`, and `check_placement` refuses the camera's
straightening with depth, as the depth is aligned to the frame as the sensor took it **(seen)**. Straightening the depth
on the camera would take `ImageAlign`, which costs about 8 ms and widens edges
([Depth](oak4/OAK4.md#depth)) **(seen)**. Decided (Matthias, 2026-11-30): the camera sends the color frame and the depth
unstraightened, and straightens only its own copy, for YOLO and the pose crops. The PC straightens both in the GPU passes
it runs already: `ImageUpload`'s kernel converts NV12 and straightens, and `DepthAligner` projects each depth point
straight onto the straightened view, nearest wins, gaps stay empty; both take the frame's `reprojection` and mirror, so
neither needs a change **(seen)**.

- **B0. The probe runs Neural Depth beside a feed.** Problem: a fed camera builds no depth, and `oak4_probe.py`'s
  `--live-sensor` runs the color sensor and the IMU only **(seen)**. The runs of 2026-11-30 came from a script outside the
  repo (`F:\_scratch\depth_beside_chain\run.py`):

  | Fed DeepMeasurement, 75 s after 10 s       | Measured             |
  |--------------------------------------------|----------------------|
  | Depth's arrival, median (p95), longest     | 28.1 (42.2), 50.1 ms |
  | Depth's frames missing by stamp            | 0 of 3750            |
  | Pose points, median (p95)                  | 17.5 (24.2) ms       |
  | Frames with a player found, without a pose | 62 of 3245           |
  | Clips, crops and joined frames dropped     | 0                    |
  | Camera CPU, mean (highest)                 | 47 (51) %            |

  deep_flow's settings, 50 fps, `P800`, `NEURAL_480`, RTMPose-l, interval 1 set in memory, flood light 1.0, USB, played
  there and back, straightened at `PC`, the color sensor and the IMU not running **(seen)**.
  To do: `run.py`'s stereo goes into `oak4_probe.py`, with its depth control and IR lights, the depth timed from its own
  capture. It has no live color to pair with, so the gaps in its own captures count, not `dropped_depth` **(deduction)**.
  Then, before B3, the baseline: fed DeepMeasurement at `PC` and at `CAMERA`, with and without the pose, two runs each, the
  color sensor and the IMU running and not. The numbers go in [OAK4.md](oak4/OAK4.md), and the table above leaves.
  Check: the run as `run.py`'s lies by the table, or the difference is explained; the spread of two runs is named.

- **B1. The camera's poses are their own message** (Matthias, 2026-11-30). Problem **(all seen)**:
  - The points travel on the tracklets (`CameraTracklet.keypoints`), from when one model gave box and points together;
    that chain is gone.
  - `KeypointJoin` holds a frame's tracklets until its poses come, and puts the slot on them from the poses. A pose message
    lost leaves them without slots, and the tracker takes the players as lost for that frame.
  - A recording made at `CAMERA` holds the points twice, in the tracklets and in the POSES track, and a replay reads the first.

  To do, on the camera:
  - `CameraPoses` in the contract, beside `CameraTracklets` and `CameraCrops`: `cam_id`, `timestamp`, and per player the
    slot and the points (`CameraPose`); with its callback. It is sent for every frame, empty for one not cut.
  - `CameraTracklet.keypoints` goes; `track_id` stays.
  - The slots come from the crop list, which leaves the camera before the pose is made and names each player's slot and
    device id on an uncut frame too. `unpack_crops` keeps both: `CameraCrop` gets the device id, its box None where it is
    not cut, and `CameraCrops` the bool `cut` in place of `crops` None. `KeypointJoin` becomes `SlotJoin`, of the tracklets
    and the crop list, by the frame's number; a frame the Script skipped has no list, so its tracklets go on without slots.
  - `dropped_tracklets` counts the tracklet messages handed on without slots; `dropped_poses` is new, from the gaps in the
    pose messages' numbers, which hold the frames the Script skipped too. Their descriptions say so.

  On the PC:
  - Inference's `CameraPoses` is renamed `CameraPoseJoin` (`camera_pose_join`, its file, settings class and group, as
    `CameraCropJoin`'s); low_flow's two settings files follow. It takes the pose messages from the camera, straightens them
    with its own `TrackletStraightening` as `CameraCropJoin` does its crops, and finds a pose by capture time and slot.
    The lookup by device id and `set_tracklets` go.
  - `TrackletStraightening` straightens a tracklet's box only, and a pose message's points.
  - The points are recorded in the POSES track only. `TRACKLET_FIELDS` keeps `keypoints`, which an old recording holds and
    which is skipped without a warning; `frame_line`, `_frame`, `replay.Camera` and `convert_recording.py` drop it. The
    layout's version stays, as a reader needs nothing new.
  - A replay at `CAMERA` keeps the recorded tracklets, and its poses come from the POSES track, through `RecordedPoses`;
    what is cut is the recording's, as at `RECORDED`. A recording without that track gives NaN points. low_flow's
    `_expect_held_tracklets` stays.
  - The tests: `keypoint_join`, `pose_gather`, `pose_crop`, `camera_poses`, `camera_crop_join`, `tracklet_straightening`,
    `chunk`, `round_trip`, `replay`, `producer_type`. The probe (`oak4_probe.py`), which reads the points off the tracklets.
  - The documents: [OAK4.md](oak4/OAK4.md#pose-chains), [CAMERA.md](CAMERA.md), [INFERENCE.md](../inference/INFERENCE.md#the-cameras-poses),
    [RECORDING.md](../recording/RECORDING.md#what-is-recorded), [TRACKER.md](../tracker/TRACKER.md) and
    [LOW_FLOW.md](../../apps/low_flow/LOW_FLOW.md).

  Check: tests, one of them a lost pose message: the tracklets keep their slots, the pose goes on with NaN points, and the
  count is 1. The probe fed LowMeasure at `CAMERA`, before and after: the points by source frame and slot within the spread
  of two runs, the boxes' arrival no later than before, every drop count 0. low_flow fed LowMeasure at `CAMERA` and
  recorded: no points in the tracklets, the POSES track holds them, and played back at `CAMERA` the poses are the recorded ones.
- **B2. Every output says whether it is straightened.** Problem **(all seen)**:
  - The frame says so (`straightened`), but with a default, so one that does not set it says False. A depth takes its
    video's value, though it is on its own camera's view. The tracklets never set it on an OAK, also where they are
    straight. The crops, and B1's poses, have no such field.
  - What is not marked the PC straightens by its frame's `reprojection` and mirror, which goes well only while the frame
    and what is found in it are in one space; B3 parts them.
  - On a frame the word leaves the mirror out, on tracklets it holds it.
  - Tracklets that come before their camera's first frame go on unchanged and marked straight.
  - A recording without info counts as straight when fed and as not straight in a replay, which straightens nothing.

  Design: an output is in one of two spaces, the image as the sensor took it, through its lens correction, or the straight
  image, straightened and mirrored. The bool names the space; the way between them (`reprojection`, then `mirror`) stays on
  the frame, found by the capture's stamp, as ROS and `TrackletStraightening` do. A depth's own view is the one space more,
  which its `DepthAlignment` takes to the first; a crop's points are put into the frame on the camera.

  Decided (Matthias, 2026-11-30):
  - An output carries only the bool; the transform stays on the frame.
  - The mirror is part of `straightened` ("straight is straight, no hidden mirrors"); the flag on the frame is the part
    still to do. No camera straightens without mirroring **(seen)**.
  - A recording gets no new field: its tracklets and poses are straight by its format, and a field that is always True
    says nothing.
  - A depth keeps the reprojection current at its hand-over, which can be newer than its image's.

  To do:
  - `straightened` is a required, keyword-only field of `CameraFrame`, `CameraTracklets`, `CameraCrops` and `CameraPoses`,
    without a default, and of every later output (a segmentation); the readings and the lens need none, as they are their
    frame's.
  - It means straightened and mirrored: True comes without `reprojection` and without `mirror`, which `CameraFrame` checks.
    No backend delivers a live frame with both True and a mirror **(seen)**.
  - The values each maker sets. The OAK4 has one for its frame and one for what its models find, equal until B3; it delivers
    a depth only beside a color frame that is not straight, at `PC` and from B3 on (grey with depth drops it).

    | Maker                              | Frame                              | Depth | Tracklets, crops, poses     |
    |------------------------------------|------------------------------------|-------|-----------------------------|
    | oak4                               | as today                           | False | as its models saw the frame |
    | oakd                               | as today                           |       | as its frame                |
    | vimba, webcam                      | False                              |       |                             |
    | replay                             | the recording's; True without info | False | True                        |
    | `OcSortTracker`                    |                                    |       | True                        |
    | smile's black, still, online frame | True, as there is nothing to undo  |       |                             |

  - A recording that says straight and holds a mirror is refused at its open, with a message that names it, by the player,
    so for a replay and for a fed camera alike. Two hold both, white_space's and hd_trio's `old/20261129-…_held_tracklets`
    **(seen)**; they no longer play, the show recordings do (Matthias: old ones need not). `test_at_camera_a_straight_recording_gets_no_warp_and_keeps_its_own_mirror` changes: no mirror.
  - On the PC one rule for every output: True passes as it is, False is straightened by its frame's `reprojection` and
    mirror. The image and the depth have it in their GPU passes, tracklets, crops and poses in `TrackletStraightening`, which
    reads each message's mark and hands it on marked True.
  - Unmarked tracklets, crops and poses of a camera without frames yet go on empty and marked True, counted in the
    uploader's and the joins' `dropped`.
  - The recording keeps its layout: `ChunkInfo.straightened` is the video's, the tracklets and poses are straight by the
    layout, so old recordings need nothing. The recorder takes only tracklets marked True (an error otherwise).
  - The documents: [RECORDING.md](../recording/RECORDING.md#what-is-recorded), [CAMERA.md](CAMERA.md),
    [INFERENCE.md](../inference/INFERENCE.md).
  - The call sites: smile (`cam/camera.py`, `online/fake.py`, `scripts/crop_faces.py`), deep_flow's
    `scripts/view_check.py`, the repo's `gl_image_check.py`, `gpu_input_timing.py`, `model_benchmark.py` and
    `oak4_probe.py`, and the tests in `camera`, `inference`, `recording`, `tracker`, smile, white_space and hd_trio that
    make one of the four.

  Check: tests, and low_flow in -sim on LowMeasure, before and after: its picture and boxes the same. The tests: each
  maker's marks; a recording without info plays unstraightened as before; a marked message passes and an unmarked one
  is straightened, once; what comes before the first frame goes on empty and is counted; a frame both straight and with a
  reprojection or a mirror is refused, a recording too; the version 2 test recording plays as before.
- **B3. The image leaves the camera unstraightened in NV12, and the models get BGR without converting back.** Problem
  **(seen)**:
  - At `CAMERA` the video output is the warp's, so the image waits for it and comes straight.
  - The models' frame goes NV12 → BGR (`to_bgr`) → straightened NV12, and the detector's resize and each pose crop convert
    it to BGR888i again, with half its chroma gone.
  - `Camera.warps` answers both "the models see a straight frame" and "the delivered frame is straight".

  Decided (Matthias, 2026-11-30):
  - Every app at `CAMERA` sends so, low_flow too: the camera has one path.
  - After a new reprojection a few frames' points can come from the one before; frames are not tagged with their warp.

  To do:
  - The sensor's (or the clips') NV12 goes to the video output and to the warp, the warp's output to the model chain only;
    `build_pipeline` takes the two. The warp's output is BGR888i, which the detector's resize and the crop Script take as
    it is, with `setMaxOutputFrameSize` `* 3` for `* 3 // 2`. `to_bgr` stays, live and fed. That the GPU's transform writes
    BGR888i is a **(deduction)**, so it is tried first; if it does not, the transform keeps NV12.
  - The two meanings of `warps` part: the delivered frame is as at `PC` (its `reprojection`, mirror flag and the sensor's
    lens, `straightened` False); the models' copy is straight, and what they find is `straightened` True.
  - Both sides take one `TiltCorrection`: the PC each frame's own `reprojection`, the camera the same as warp config, sent
    at each new one. Fed, the frame carries the reprojection of its own `SentClip`, as the correction follows the sender.
  - Live, neither output holds the other up: the warp's input keeps the newest frame and does not block. Fed, the warp
    blocks, so each frame has its config; the Script sends the image first, then the config and the frame to the warp.
  - A frame the warp skips shows: with `TWO_MODELS` in `dropped_crops`, as now **(seen)**; with `DETECTOR` by the gaps in
    the tracklet messages' numbers, in `dropped_tracklets`, whose description then says so. No flow app runs `DETECTOR`, so
    that count is the probe's, and it holds the frames the detector skips too **(seen)**.
  - Live, a warp that stops no longer stops the image, so the reopen after 5 s without frames does not see it
    **(deduction)**, as it does not see a stopped detector today. [OAK4.md](oak4/OAK4.md#the-color-warp) says so.
  - The exposure region is placed off the frame's own transformation, as at `PC`.
  - What goes: `Oak4SensorControl`'s `cut_size`, `part_to_sensor` and `straight_intrinsics`, with their tests;
    `centered_part` stays, for `read_frame_lens`.
  - The tests that hold today's way change: `test_frame_flags`, `test_clip_input`, `test_control`.
  - The probe straightens the frame that came back itself (`straight_image`) before it compares it, or its points, with
    the PC's (`report_points` too).
  - The documents: [OAK4.md](oak4/OAK4.md#the-color-warp), [CAMERA.md](CAMERA.md),
    [RECORDING.md](../recording/RECORDING.md#what-is-recorded), [LOW_FLOW.md](../../apps/low_flow/LOW_FLOW.md).
    [OAK4.md](oak4/OAK4.md#tilt-correction) also gets: after a tilt step of 0.25° one depth **(seen; live only)** and a few
    frames' camera points can use another reprojection than their image; accepted, not worth the code. Possible fix: a
    short history of reprojections per camera, looked up by each output's stamp, or frames tagged with a warp id.

  Check, the probe fed 20261130-170746_DeepMeasurement at `CAMERA`, the chain running, the same run before and after:
  - each frame back equals the one sent, the join's drops are 0, and its arrival is that of a run at `PC` without a
    chain, next to it, within the spread of two such runs;
  - the points' distance from the PC's is the one before, within the spread of two runs: not equal to the bit, as the
    crops keep their full chroma **(deduction)**; for the size, l w8a16 on show_v2 is 0.27 (0.67) % of the box **(seen)**;
  - the exposure region lands as at `PC` (test).

  Check of the recording, low_flow fed LowMeasure at `CAMERA` and recorded: the chunk has `straightened` False, and
  replayed the points are on the image. LowMeasure is itself not straight, so it goes through the warp **(seen)**.
- **B4. The pose chain beside depth.** Problem: `check_placement` refuses it, for a reason B3 takes away: the depth's
  alignment is made from the first video frame's transformation, which is the sensor's again **(seen)**. To do: the
  refusal of depth goes (`CYLINDRICAL`'s stays), with its test and the text of [OAK4.md](oak4/OAK4.md#tilt-correction) and
  [CAMERA.md](CAMERA.md). Check, the probe live at `CAMERA` and at `PC`, two models, depth on, no player: the whole
  `DepthAlignment` (both lenses, rotation and translation; the log line holds the translation only **(seen)**) is `PC`'s,
  and so is `dropped_depth`. The probe prints both.
- **B5. deep_flow gets the `CAMERA` pose producer.** Problem: its camera is built with `ModelChain.OFF` and placement `PC`,
  and it has no choice of pose model on the camera **(seen)**. To do, as low_flow has it:
  - `PoseProducerType.CAMERA`; `model_chain` and placement from the producer; `pose_model`, `CameraPoseJoin` and
    `CameraCropJoin` with their settings; the camera's picks in the tracker; no PC detector with it. The tracker takes
    `max_players` from the settings, as the camera does; today it has a literal 1 **(seen)**.
  - The crop step accepts no crops: the pose crops are `CameraCropJoin`'s and deep_flow has no segmentation, so inference's
    crop step has none, and `CropExtractor` takes its first crop's settings today **(seen)**. With a test: it hands on
    nothing and raises nothing.
  - `expected_tracks` gets `TRACKLETS`, and the recorder hears of them through `_expect_held_tracklets`, as low_flow's.
  - A new settings file `setup/camera.json`, from Matthias's latest save of `studio.json`, has `pose_producer` `CAMERA` and
    `pose_crop.interval` 1, as measured 2026-11-30 (RTMPose-l beside Neural Depth, B0's table);
    `studio.json` keeps `PC` and 2. It is made after C2 of [INFERENCE_PLAN.md](../inference/INFERENCE_PLAN.md), which
    changes deep_flow's settings files.
  - The documents: [INFERENCE.md](../inference/INFERENCE.md#the-cameras-poses) (which apps, the PC detector),
    [OAK4.md](oak4/OAK4.md#the-backend), [CAMERA.md](CAMERA.md), [RECORDING.md](../recording/RECORDING.md).

  Check: tests of `producer_type` and of the crop step; in -sim on DeepMeasurement the app starts with each producer, and
  `CAMERA` shows its POSES track; live with `CAMERA`, no player, a recording: its
  `straightened` is False and it holds the alignment.
- **B6. deep_flow feeds a recording through the OAK4, with the recording's depth beside it** (Matthias, 2026-11-30).
  Problem: deep_flow's -sim plays on the PC only, so its camera's poses can't be seen on a recording; and a fed camera
  computes no depth (`depth_model` is None with clips), so a feed alone leaves the view without depth **(seen)**. To do:
  - low_flow's `replay` setting in deep_flow's camera group: in -sim, on, the recording plays on the PC; off, the player is
    the OAK4's `clips`. `replaying` then decides the producer, as low_flow's, not the player's presence.
  - The OAK4 given a depth group and clips plays the recorded depth. The player hands a frame's color and then its depth,
    with one stamp and the same `SourceFrame` **(seen)**, so a depth belongs to the color frame sent last: the camera keeps
    it under that frame's number in `ClipInput`, not by `SourceFrame`, which comes again at a loop. When the color comes
    back its depth goes out after it, with the color's stamp, its `SentClip`'s reprojection and the mirror, `straightened`
    False. That a depth is always in before its color is back, 9 ms after its send, is a **(deduction)**, so one that comes
    later goes out at once, by the same number.
  - A color that never comes back takes its depth with it (counted in `dropped_clips`); one back without a depth while the
    recording holds depth counts in `dropped_depth`. `DepthFrames` and `DepthMatch` stay the live depth's.
  - `ClipInfo` gets the chunk's `DepthAlignment`, which the depth frame carries, and its confidence goes with it. Each
    depth goes into the readings' rate and latency (`rates.add_depth`), as live and in a replay.
  - low_flow, without a depth group, is unchanged: its player plays no depth **(seen)**.
  - Tests of `ClipInput` and the camera: a pair back, a color dropped, a depth that comes later, a loop.
    [OAK4.md](oak4/OAK4.md#fed-a-recording) ("depth is not fed"), [CAMERA.md](CAMERA.md) and the docstrings of `oak4.Camera`
    and deep_flow's `main.py` follow.

  Check, deep_flow fed DeepMeasurement with `camera.json` and `replay` off: the points lie on the person, against the
  recording's own PC poses, by source frame, over the frames that have poses (every second one, as `studio.json`'s interval
  is 2 **(deduction)**); each frame on the board has its depth, with the color's stamp; the aligned depth is the PC
  replay's of the same source frame, both started at the same frame, but for the few pixels a tilt up to 0.01° apart moves;
  `dropped_clips` and `dropped_depth` are 0.

- **B7. The whole, measured.** Problem: B3 to B5 change what the camera's GPU and CPU do beside Neural Depth, and no step
  shows what that costs the depth. To do: B0's runs at `CAMERA` with the pose again, fed DeepMeasurement (no player needed);
  the numbers go beside B0's in [OAK4.md](oak4/OAK4.md). Check: no depth frame missing, the depth's arrival within the spread
  of B0's two runs at `CAMERA` with the pose, the points' drops 0, the points on the straightened image. The camera's CPU is
  noted. What the chain itself costs the depth is B0's pair with and without the pose.

## Open

- On location, hd_trio (OAK-1 W, IMX378 at `P1080`): the lens intrinsics are asked at the mode's size from the full sensor
  width, while the 1080/4K modes read the middle 3840 of 4056 columns, so the focal is about 5 % short **(deduction)**. Fix:
  ask the intrinsics for the part of the sensor the mode reads (the call's crop corners). Check at the first open there:
  the `lens:` line reads about 92° and a straight edge stays straight.
- Rebuild the camera when a start-only setting changes (pose model, fps, ...), without restarting the app.
  Today such values are copied once in the camera's constructor and only a lost camera reopens it.
- One measurement, after the remaining camera work (Matthias, 2026-11-30): the points finished on the camera
  ([OAK4.md](oak4/OAK4.md#pose-chains)) and B3, fed at 50 fps with 3 players, l and m. Checked: the image's arrival on the PC in ms against the runs before (fed, l, 14.5 to 17.5
  **(seen)**; live 39.3 at 60 fps **(seen)**, but from before the warp went to the GPU **(deduction, from its date)**, so
  the live comparison also needs a run of the code before B3), with and without the models beside it; the points against the PC's, 0 drops, the pose's arrival
  in ms against the w8a16 runs before (l 29.4, m 20.8) and the camera's CPU; and the crop's time split, at the sustained and the default profile: the NPU's own time from the device's DEBUG log ("NeuralNetwork inference
  took", **(seen)**) against the crop's, which also holds its ImageManip, its waits and the input's conversion. Qualcomm AI
  Hub lists RTMPose-m at 1.75 ms on this chip's NPU, the round trip here is 4.1 to 4.6 ms a crop **(research)**; no rebuild
  follows from it. The numbers go in `OAK4.md`.
- `ImageAlign` gets a GPU backend: Luxonis's open PR 2212 (depthai-core, develop) adds `ImageAlign.setBackend`
  (CPU, GPU, AUTO) on RVC4. GPU is an OpenCL forward shift, nearest wins, with a 1-pixel hole fill; a fused CPU path is
  said to beat the DSP; depth is also rescaled into the target camera's z **(site fact, not read here)**. Today's 3.12.2
  runs it on the DSP, +8 ms **(measured)**. When released: the CPU and GPU backends measured against the PC's alignment,
  and the 10 to 20 px widening checked again.
- A recording keeps no slots (`TRACKLET_FIELDS`): replayed on the PC, the tracker picks from the recorded tracklets with
  the same function **(seen)**, from another start than the camera's, so it can pick a person the camera did not pose
  **(deduction)**.
- The OAK4 is to run standalone, as an OAK App **(site fact)**. Depth alignment then needs a home: `ImageAlign` is
  the only alignment on the camera and fattens near objects ([Depth](oak4/OAK4.md#depth)), and its firmware cannot be
  changed. The options are to keep sending raw depth with its `DepthAlignment` to a PC that runs `DepthAlign`, or to
  run the same reprojection as a host node on the camera's CPU, whose speed for 144,000 points a frame has not been
  measured. A Script node is too slow for it **(deduction)**. Nothing to do until the OAK App is planned; its first
  step then is that measurement.
- white_space's seams with each unit's own lens, compared by eye with the shared lens before (Matthias). Unit F124's
  lens reaches 61.3° left of its center, so at `fov` 127 its left edge near the horizon is about 22.5 px black
  (open log, 2026-11-27) **(seen)**; whether that shows at its seam, and whether `fov` or the overlap answers it,
  is open.

## Rules it touches

- A stage hands on its items in capture order
- A stage that drops an item hands on its result as missing
- A stage that drops an item shows the count to the user
- Inside a package, code that does the same is written once
- Fix a problem where it is made, not where it shows
- Keep settings files in sync with code changes
- Remove obsolete pathways instead of leaving parallel legacy ones
- Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change
- Name a concept by its textbook word, and use that one word everywhere the concept appears
- Similar things share the noun and differ by a qualifier
- Update all affected call sites in the same change
- The same setting has the same name on every camera
- A setting that several cameras have is written once
- A camera's pipeline holds only the stages its settings ask for
- A camera refuses a sensor mode its sensor does not have
- A camera is agnostic of the stages before and after it
- A thread's loop catches an exception per item, logs it and goes on with the next
- Log exceptions with context; never fail silently
- Clean up in an explicit stop or teardown, never in `__del__`
- A thread that waits for a moment waits on a `utils.Waker`
- Settings connect the user and a component, not two components
- Downstream of the camera, take time from the frame or the tick instead of reading a clock
- Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from
  settings
- A package is one thing, and its name is that thing
- Its `__init__.py` holds what other packages use
- Its files each hold one class or one subject, named after it
- Its tests sit in its `tests/` folder
- A docstring says what the thing is
- Keep `Field` descriptions to one short line of panel text: what the value is and its unit
- Mark anything not verified in code
- A document describes what is built; what is not built is in the plan
- Stamp a frame or tracklet message once, where the backend hands it over, with its moment of capture where the
  device reports one, else its arrival
- `oak_device/` holds only code that reads the same on depthai 2 and depthai 3
- The OAK-D gets no new stage on its device
- Prefer a PC stage for every stage a camera runs on its device, depth aside (low_flow's `CAMERA` goes against it on purpose, to compare; deep_flow's by B, decided)
- Use the terms in `.claude/rules/glossary.md`
- Use a `Protocol` for what a consumer needs from a collaborator
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names
- The parts of one capture carry one stamp
- Prefer the design with the lower latency, measured in the context of the app
- Avoid unnecessary copies
- Read `time.perf_counter()` for every stamp and duration
- A failing callback does not stop the others
- A settings class mirrors the code it configures
- Only the tracker ends a player
- A stage treats a missing value the same whatever its cause
- A stage inside the data pipeline has its own thread only when it blocks or would hold up the others
- Name public data-flow methods by execution timing
- Prefer a description for every field and panel shown to the user
- The camera pipeline stays fixed (A2 sets the OAK4's lost time, decided)
- A value derived from pose data, a threshold on it included, is the pipeline's and so are its settings
