# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by inference, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## J. After the build

- **J1. The IMX378's lens in its 1080 and 4K modes.** Problem: `read_lens_calibration` asks the factory
  intrinsics at the mode's size (`getCameraIntrinsics(socket, 1920, 1072)`), which scales the full sensor's width
  to the frame **(seen)**. The IMX378's 1080 and 4K modes read the middle 3840 of its 4056 columns, so the focal
  the warp takes is about 5 % short: the frame spans about 92° where the open log says 97°, players are about
  5 % larger than `fov` says, and straight lines bow slightly toward the edges **(deduction; no IMX378 was
  attached)**. hd_trio on location runs this mode (umu.json: color, `P1080`, square, `fov` 95; its OAK-1 W units
  are deployed there) **(seen)**; with the nominal lens before, the same error was about 3 %. To do: each sensor
  mode names the part of the sensor it reads, and the intrinsics are asked for that part (the call's crop
  corners), so the focal and center are the mode's own. Checked at hd_trio's first open on location with this
  code: each unit's `lens:` line reads about 92°, and a straight edge stays straight from side to side, which
  also shows whether this lens is equidistant as the White Space ones are (measured on those four only). Rule:
  "Fix a problem where it is made, not where it shows".

## N. The app chooses whose poses it takes

The goal (Matthias, 2026-11-29): low_flow can take its poses from the OAK4, its YOLO and tracking included, to find out
which way is better, and whether the camera holds 60 fps at the same or similar quality. First with 1 player, on fed
flow recordings. Two settings (Matthias, 2026-11-29): the app's `pose_producer` (`Field.INIT`) is whose poses it takes,
the camera's `model_chain` what the camera runs, as today. One word for the concept, CLAUDE.md's "producer": the
protocol `PoseOutput` becomes `PoseProducer`, and each app's enum of them is its `PoseProducerType`, as `ModelType`.
`PoseSource` does not fit: the glossary's source takes no items, and all three take the crop step's poses. low_flow runs
`DETECTOR` with `person_detector` off **(seen)**, so the camera's YOLO and tracker already are its; new are the
keypoints. Built in this order: N0a, N0b, N1 to N4.

- **N0a. The OAK4 is fed a recording.** Problem: no players are in front of the camera (Matthias, 2026-11-29), so its
  pose chains cannot be measured or compared live, and the chains never see the same video. Depth is not fed (Matthias,
  2026-11-23 and 2026-11-24). To do: `oak4.Camera(clips=)`, a `ClipSource`, as the OAK-D's clip camera.
  - Pacing (Matthias, 2026-11-29): a recording reaches the camera at its own rate, 50 fps for the flow recordings
    **(seen)**. Each frame is sent on the player's callback: no second pacer, no repeated frames. 60 fps is the probe's
    alone (N0b).
  - The frames source: `build_pipeline` takes a node's output as `frames` and links it to several nodes, while an input
    queue belongs to one node's input **(seen)**. So a `Script` node stands in for `add_camera`: the queue feeds its
    input, and it forwards each message to its output, stamp, number and transformation with it, without a copy
    **(deduction)**. A queue per consumer would send each frame several times. Not `setMockIsp`: it takes a
    `ReplayVideo` node, which plays files itself **(seen)**, so it would bypass our player.
  - `control` and the IMU are optional in `build_pipeline` and `PipelineOutputs`, left out with clips, as are Neural
    Depth and the sensor and IR controls. Today the control and the IMU are always there **(seen)**.
  - The input queue is `createInputQueue(maxSize=1, blocking=False)` (its default is 16 **(seen)**): a slow chain drops
    the oldest waiting frame and never holds the player's thread. Frames are numbered from 0 at each open; a gap in the
    numbers that come back counts in `dropped_clips` (`SequenceGaps`).
  - The stamp is the send's own, on depthai's clock, in both `setTimestamp` and `setTimestampDevice`. The recorded
    capture, which the OAK-D's clip camera stamps, would add the recorded latency to every latency measured.
  - The recording's lens and size go into the message as its `ImgTransformation`, so the first frame back brings the
    lens, and `keypoints_in_frame` can remap **(deduction)**. `ClipInfo` gains the lens, size and mirror, which only the
    player's `ChunkInfo` has; `ClipFrame` gains its readings and its source frame (chunk and number), as its `metadata`
    is an `object` the camera package cannot read **(seen)**. The sender keeps them by sequence number.
  - A frame that comes back goes on with its own recorded tilt and roll (into `TiltCorrection`), exposure, ISO and
    source frame, and the recording's lens and mirror. `ImgFrame` has no setter for exposure and ISO **(seen)**, so they
    are the sender's. A frame without a reading gets the mount alone; a straightened recording gets no reprojection, as
    in `replay.Camera` **(seen)**.
  - The first open waits for the clip info, on a `utils.Waker`, as the OAK-D's clip camera; a stop ends the wait. A clip
    of another size than the info's is warned of once and not sent.
  - Today 5 s without a frame reopens the camera **(seen)**. With clips, only a sent frame that does not come back in
    that time does, so a stopped or paused player sends nothing and the camera stays open. A loop or a seek carries the
    numbers and the stamps on, so the join holds; the device's tracker sees the video jump, and an id may carry over to
    another player **(deduction)**.
  - low_flow gets an INIT `replay`, default on: "In -sim, play the recording on the PC; off, feed it to the OAK4". What
    the recorder expects (`camera_detecting`) follows it: fed, as live. A fed camera makes its own tracklets, so "live"
    below holds for it too.
  - The flow recordings are 992x800 and the player hands NV12 (`nv12=True`), as the camera's P800 frame, so no
    conversion and no scaling, only the strides and planes **(seen; the strides deduction)**. At 50 fps that is about
    476 Mbit/s to the device and as much back, so it is fed over USB, not Ethernet **(deduction)**.

  Files: `modules/camera` (`source.py`, `frame.py`; `oak4`: `camera.py`, `pipeline.py`, `clip_input.py`) and its tests;
  `modules/recording/player` and the tests that make a `ClipInfo` or a `ClipFrame`; low_flow's `settings.py`, `main.py`
  and `setup/studio.json`; OAK4.md, CAMERA.md, RECORDING.md.
  Check: unit tests (planes and strides; both stamps and the numbers; each frame back with its own readings and source
  frame; tilt and roll into `TiltCorrection`; the first open waits and a stop ends the wait; a paused player reopens
  nothing, an unanswered send does); one low_flow -sim run with `replay` off, about 15 s, which **needs the OAK4**:
  frames and tracklets come at 50 fps, `dropped_clips` stays 0. One commit.

- **N0b. The probe feeds a recording at 60 fps.** Problem: whether the pose chains hold 60 fps is not known, no chain's
  rate is measured (OAK4.md), and the flow recordings play at 50 **(seen)**. To do: `scripts/oak4_probe.py` gets a
  `--recording` flag; no second script. It decodes a stretch into memory as NV12 and is itself the `ClipSource` of
  `oak4.Camera(clips=)`, handing its frames on at 60 fps, paced on a `utils.Waker`, without depth.
  - It checks what N0a deduces: both stamps, which N0a's send sets, come back through `capture_time`; the sequence
    numbers survive the `Script` node, the chain and the tracker; the crops' keypoints land in the frame.
  - It reports `link`, the frames sent and the rate they were sent at, the frames back, `dropped_clips`, the messages
    with boxes and with keypoints a second, `KeypointJoin`'s `joined` and `dropped`, and the latency.
  - `ONE_MODEL` and `TWO_MODELS`, 10 s each, on `20261112-125832_measure_v2`, at 60 fps sent. This says before N1
    whether the camera holds about 60 fps.

  Files: `scripts/oak4_probe.py`, OAK4.md (the chains' rates).
  Check: the two runs, which **need the OAK4 attached and Matthias's go**. One commit.

- **N1. The camera's keypoints in the crop they belong to.** Problem: `Inference.keypoint_window` fits the keypoints to
  a window from its own `crop_aspect` and `crop_padding` (0.0, where low_flow's crop pads 0.1) and a `frame_aspect` no
  app passes (1.0, where the frame is 5:4); the crop step then pads that window again and cuts another, and leaves the
  points as they were **(seen)**. The points are also the newest tracklet's, of an earlier capture than the image whose
  stamp they get **(seen)**. Whoever runs a pose chain with the model off sees skeletons of the wrong size and late, and
  wrong joint angles **(deduction; no app runs one)**. To do: `CameraPoses` (`modules/inference/pose/camera_poses.py`),
  a join (glossary) of the crop step's poses and the camera's keypoints of one capture.
  - It takes the crop step's poses with their crops (`submit`, an `ImageCallback`), whose box is the window cut at the
    image's capture **(seen)**; the uploader's straightened `CameraTracklets` (`submit_cam_tracklets`), kept in a
    `utils.CaptureStream` per camera, as in the other joins; and the tracker's players (`set_tracklets`), which give
    each `track_id` its device id, taken when the pose is submitted, as the device reuses its ids (`SMALLEST_ID`)
    **(seen)**.
  - The image's tracklets come after its crops **(deduction)**, so a pose waits for the message of its own capture, or
    for a later one, which says it never comes. It goes on with the keypoints of its device id's NEW or TRACKED
    tracklet, normalized to its box. No keypoints, no tracklet, no crop or a NaN box: on with NaN points, as is a LOST
    tracklet, whose source detection may be an old one **(deduction)**. An empty set goes on as it is, in its place.
  - After a lost id the poses are NaN up to `lost_timeout` (2 s): the tracker holds the player on the lost id and takes
    no new one until then **(seen)**. The PC still cuts the old box in that time, until `detection_timeout` (2 s)
    **(seen)**, so the two ways differ there.
  - A set of several cameras goes on whole, once each of its cameras has its message or a later one.
  - It has its own `utils.Stage`, as `InferenceFrameJoin` and `RecordingJoin`: joins run on their own stage. The submits
    only queue; past 16 waiting sets the oldest goes on with the missing points NaN, held and counted on its thread, in
    `dropped` on the panel (`CameraPosesSettings`, in each app that has it).
  - `keypoint_window`, `frame_aspect`, `crop_aspect`, `crop_padding` and the keypoints branch of `Inference._frame` go,
    so every box is predicted alike. `Tracklet.keypoints` has no reader left and goes; `CameraTracklet.keypoints` stays.

  Files: `modules/inference` (`inference.py`, `pose/camera_poses.py`, both `__init__.py`),
  `modules/tracker/tracklet.py`, deep_flow's and low_flow's `setup/studio.json` (`crop_aspect` and `crop_padding` go),
  INFERENCE.md, INPUT_THREADS.md.
  Check: unit tests (in a 5:4 image with a padded box a keypoint lands where it is in the crop; keypoints wait for their
  own capture; a lost, missing or uncut player goes on with NaN points, in order; a device id reused while the pose
  waits gives it no other player's points; after a lost id its poses are NaN until `lost_timeout` ends it; a set of two
  cameras goes on whole; the bound counts; the window test in `test_inference.py` goes), inference's and the tracker's
  tests. Not run in an app before N3.

- **N2. One producer of poses, named by the app.** Problem: three places decide whose poses come out: `Inference._frame`
  (the keypoints, gone with N1), `PoseEstimator.submit` (the pass-through with the model off) and `RecordedPoses`, which
  reads `pose.enabled`, forwards the crops to the model and starts and stops it; the flow apps repeat the choice in
  `_on_asked` **(seen)**. Who adds a producer changes all of them. And a replay cuts by its own count of sets, so on
  other frames than the recording, and a recording does not tell a frame nobody asked poses for from one with nobody
  in it: both hold null **(seen; the other frames deduction)**. To do:
  - deep_flow and low_flow get `pose_producer: Field[PoseProducerType]` in `PoseGroup`, before `pose`, INIT, "Whose
    poses the app takes: the PC's pose model, or the recording's in replay": `PC`, the default and what their files play
    today, or `RECORDED`. The app makes that producer alone, adds its `submit` to the crop step, hands it to `Inference`
    as its `PoseProducer`, and starts and stops it. With `RECORDED` in -sim no `PoseEstimator` is made, so no model is
    loaded.
  - A live start with `RECORDED` saved runs the PC model and logs one warning; no refusal (Matthias, 2026-11-29).
  - The poses track keeps the format's rule, as the tracklets do: null is a frame not asked, an entry a frame asked,
    empty with nobody in it (Matthias, 2026-11-29). Today a frame asked with nobody is null, and a pose without points
    is left out (`pose_arrays`) **(seen)**. `RecordingJoin` writes `{}` for a capture asked whose poses name nobody,
    which it knows when it releases the capture (`RecordedCapture.asked`) **(seen)**, and a pose without points with
    NaN points. Every NaN in a line (poses, tracklet keypoints, the readings' tilt and roll, NaN without an IMU reading
    **(seen)**) is written as `null`, which is JSON, where Python's `json` writes `NaN`, which is not; the writer
    refuses a NaN (`allow_nan=False`). numpy reads `null` back as NaN **(seen)**; the readings are read without numpy,
    so the reader turns their `null` back into NaN **(seen: `chunk._frame` gives None today)**. A `NaN` in a chunk already
    written still reads. No field is added; the version stays 2. It
    stays here, before the comparison (Matthias, 2026-11-29).
  - RECORDING.md (What is recorded) states the rule once, for every track of a frame's line, with an example line:
    `null` is a value not there, at the level it stands: a track's `null` a frame not sampled, a `null` in an entry a
    value missing; an empty entry a frame sampled with nobody in it (Matthias, 2026-11-29).
  - The two deep_flow recordings converted with poses (`20261121-010616_measure_confidence_v2`,
    `20261124-102304_Test_v2`) cannot tell a frame not asked from one with nobody, so their poses go: data is good or
    it goes (Matthias, 2026-11-29). Their video, depth and tracklets stay; the originals stay in `old/`. The converter
    keeps no poses again, so a converted recording has no poses track.
  - A cut with nobody in it counts as asked, so its empty set ends the player in replay as live. Today it does not:
    `_on_asked` says `bool(asked) and posing`, and the crop step tells a size not cut and a cut with nobody by the same
    empty dict **(seen)**. Its asked callback gives None for a size not cut, and `asked` is cut and posing, whoever is
    in it. The recorder does not wait for poses of a cut with nobody, as an empty set names no camera and no capture
    **(seen)**: `expect_poses` says both, asked and whether poses come.
  - A replay with recorded poses cuts exactly the asked frames: the crop step takes, in place of the pose crop's
    `interval`, a `Protocol` that says per camera and capture whether it is cut, which `RecordedPoses` fulfils from the
    frame's metadata: a frame with a poses entry is cut; a chunk without the poses track cuts every frame. The
    segmentation's crop keeps its interval. An entry without a player's pose gives that player NaN points, an empty
    entry is an empty set; a null frame is not cut.
  - `RecordedPoses` only plays: no `PoseEstimator`, no `pose.enabled`, no forwarding; `plays(cam_id)` is the player's
    word alone. It hands on every set it gets: a recording or a chunk without poses gives the players with NaN points;
    an empty set goes on, so a player ends. Today poses leave by their due moment, so a frame without a latency would
    pass an earlier one **(deduction)**: a set is due no sooner than the set before it, and an empty set right after it;
    a jump starts anew.
  - `PoseEstimator` with the model off (`enabled`, kept in every app, the switch of the PC model alone) hands the
    players on without points, whatever they carry.
  - `_on_asked`'s `posing` follows `pose_producer`: `PC` asks `pose.enabled`, `RECORDED` asks `RecordedPoses.plays`. The
    `has_points` in it goes in all four apps, its import in hd_trio and white_space too.
  - white_space and hd_trio keep the pose model only, and get no setting.

  Files: `modules/inference` (`inference.py`, `pose/pose_estimator.py`, `pose/recorded_poses.py`,
  `preprocessing/crop_extractor.py`), `modules/recording` (`chunk.py`, `recording_join.py`, `recorder.py`), their tests
  (`test_recorded_poses`, `test_pose_estimator`, `test_crop_step`, `test_chunk`, `test_recording_join`,
  `test_recorder`), `scripts/convert_recording.py` and `test_convert_recording`, the two recordings' `.mkv` files, deep_flow's and low_flow's `settings.py` and `data/settings/setup/studio.json`, the four apps'
  `main.py`, INFERENCE.md, INPUT_THREADS.md, RECORDING.md (What is recorded, The recorded poses). The scripts that build
  `DeepFlowMain`: `pose_recording_probe.py`, `cadence_probe.py` and `depth_velocity_capture.py` set `pose_producer`
  before the app is made, as `white_space_probe.py` sets its INIT fields **(seen)**; the capture's `--set` comes after
  it, too late for an INIT field **(seen)**. The `pose.enabled` the first two set stays for `PC`.
  `pose_recording_probe.py play` counts a pose its recording has none for as `without` **(seen)**: the NaN points handed
  on for it are as recorded, and it counts a failure only where the recording has the pose.
  Check: unit tests (`RecordedPoses` without a model; NaN points for a pose without points and for a missing track; a
  null frame is not cut; a cut with nobody is written `{}`, is not waited for, and ends the player in replay; a chunk
  without poses cuts every frame; NaN written as `null` and read as NaN, the readings' too, an old `NaN` read; version 2's kept chunk reads as before; an empty set and
  a frame without poses in capture order; the model off; live `RECORDED` runs the PC model and warns once); one
  deep_flow -sim run of `pose_recording_probe.py record`, about 12 s, which plays the settings file's recording with
  the PC model at the file's interval and records it again, as no deep_flow recording holds poses in the new format
  **(seen)**; then `pose_recording_probe.py play` on it, about 12 s: every recorded pose matches. The two recordings
  whose poses go: their info says no poses, and their video, depth, confidence and tracklets are as before (md5 of
  each stream, the tracklets frame by frame).

- **N3. low_flow takes the camera's poses.** Problem: the OAK4 can run the poses, and low_flow's user cannot take them
  in place of the PC's, which cost its GPU **(seen)**. To do:
  - low_flow's `PoseProducerType` gets `CAMERA`, and N1's `CameraPoses` with its settings as `camera_poses` in
    `PoseGroup`. The camera keeps its own `model_chain`, visible and saved, which chooses the chain compared:

    | `pose_producer` | Live or fed: `model_chain`, the producer              | -sim on `replay.Camera`                 |
    |-----------------|-------------------------------------------------------|-----------------------------------------|
    | `PC`            | any with boxes (its file: `DETECTOR`), the PC's model | the PC's model on the replayed video    |
    | `CAMERA`        | `ONE_MODEL` or `TWO_MODELS`, `CameraPoses`            | `CameraPoses` on the recorded tracklets |
    | `RECORDED`      | as `PC`, with one warning (N2)                        | `RecordedPoses` on the poses track      |

    The recorded tracklets carry their keypoints **(seen)**; a recording made with `DETECTOR` has none, so its players
    go on without points.
  - A wrong pair is refused at start with a `ValueError` that names both settings, before anything is made, the practice
    of `require_model_chain` **(seen)**: `CAMERA` live or fed needs `model_chain` `ONE_MODEL` or `TWO_MODELS`; `CAMERA`
    with the PC detector on is refused, as the players' device ids would be the SORT tracker's, so the keypoints would
    match nobody, or the wrong player **(deduction)**.
  - The camera runs its model on every frame, whatever the pose crop's `interval`; its poses come at the interval, and
    the keypoints between are not used. `pose.enabled` does nothing unless `PC`.
  - `_on_asked` with `CAMERA`: poses come for every set the crop step cut. `pose_drops` counts `CameraPoses.dropped`.
  - The OAK4's chains do not change: `ONE_MODEL` runs YOLOv8n-pose at 512x288, `TWO_MODELS` YOLOv6n at 512x288 and
    Lite-HRNet at 192x256 on each player's crop, the device's `ObjectTracker` on the boxes of either; the archives are
    in `data/models` **(seen)**. The 5:4 frame is stretched into the 16:9 input and the keypoints are normalized to the
    frame **(seen)**; that they land is what the fed run shows.
  - It goes against "Prefer a PC stage for every stage a camera runs on its device" on purpose, to compare the two.

  Files: low_flow's `settings.py`, `main.py`, `data/settings/setup/studio.json` and tests, INFERENCE.md, RECORDING.md,
  LOW_FLOW_PLAN.md ("the inference moves to the camera later": the pose has its option).
  Check: unit tests (the two refusals name both settings; -sim on `replay.Camera` asks no `model_chain`); two low_flow
  fed runs of a flow recording, about 30 s each, which **need the OAK4**, `ONE_MODEL`, then `TWO_MODELS`: the skeleton
  lies on the player, and 10 s of each are recorded; two -sim runs, about 15 s each, on one of them: its `CAMERA` and
  `RECORDED` show the same skeleton.

- **N4. The ways compared at 50 fps, on the same fed video, with 1 player.** Problem: which way is better is not known,
  and the app does not show a way's pose rate. Whether the camera's poses hold 60 fps is answered by the probe (N0b).
  `tracker_fps` counts the camera's tracklets before their keypoints are joined, so not the poses of `TWO_MODELS`
  **(seen)**.
  - What limits the rate today: `input_fps` is 50 in the settings file, for the 50 Hz mains, and is the camera's `fps`
    **(seen)**; `pose_crop.interval` is 2, so 25 poses a second **(seen)**; on the PC, the pose model takes one batch at
    a time and drops the one waiting **(seen)**. On the OAK4, the detector at 640x512 holds 60 fps (OAK4.md, measured);
    a chain's rate is N0b's. Its first network lets frames go while it is behind (`setBlocking(False)`), and the tracker
    sees only those it ran, so `ONE_MODEL` falling short is a lower rate and no drop **(seen; the effect deduction)**.
    `TWO_MODELS` runs its pose model once per detected player, and some of its nodes (depthai_nodes) run on the PC, in
    Python **(deduction)**.
  - What the app shows: the camera's `video_fps`, `tracker_fps` and `tracker_latency`, `dropped_tracklets`, the panel's
    `pose_drops`, and `POSE_LATENCY_RAW` and `POSE_LATENCY_SMOOTH` on the time series; a recording keeps each frame's
    `pose_latency` and `tracklet_latency` **(seen)**.
  - What it lacks, to build: `pose_fps` and `pose_min_fps` in `CadenceSettings`, pinned, counted in `_on_pose_frames` at
    the RAW stage, a set with points (`has_points`) counting once, with the `utils.FPS` the other rates have. No
    benchmark tool: the camera alone is N0b's probe. And each fed frame's source frame (N0a) goes into `FrameMetadata`,
    so the frames of two recordings can be matched; a field added keeps version 2.
  - The runs, by Matthias, which **need the OAK4**: `replay` off, at 50 fps, and `pose_crop.interval` 1, for the
    comparison alone. The same flow recordings (`20261112-125832_measure_v2`, 35 s, and the first minute of
    `20261112-130105_show_v2`) through `PC` with `DETECTOR`, `CAMERA` with `ONE_MODEL` and `CAMERA` with `TWO_MODELS`:
    read `pose_fps` and its minimum, the drops and the latencies, and record 20 s. The quality is the three recordings
    held side by side, matched by source frame; they hold the video, the tracklets with their keypoints and the player's
    poses **(seen)**. All see the same decoded video, so the differences come from the models, each way's boxes included
    **(deduction)**.
  - Live, one sanity check of about 30 s, once a player is there.
  - The table, per way: frames sent (those back and `dropped_clips`), frames with boxes, frames with points, `pose_fps`
    and its minimum, the drops, the pose latency and the box latency (the recorded `tracklet_latency`, as
    `tracker_latency` is read before the join **(seen)**). Latencies are compared among the fed ways only: a fed frame
    is stamped at its send, a live one at its capture.
  - Caveats:
    - A fed way sees H.264 video where the live camera's models see its raw frame, and a fed camera runs no sensor, so
      its load is below live's **(deduction)**.
    - `TWO_MODELS` crops with padding 0.0, the PC with 0.1; `ONE_MODEL` sees 512x288, `DETECTOR` 640x512 **(seen)**.
    - The PC's rate includes the segmentation's load on the same GPU. In `CAMERA` the pose crop is still cut on the GPU,
      with nobody reading it **(seen)**.
    - `TWO_MODELS`' boxes wait in `KeypointJoin` for their keypoints, up to 8 frames, 160 ms at 50 fps **(deduction)**.

  Files: low_flow's `settings.py` (`CadenceSettings`), `main.py`; `modules/recording` (`chunk.py`, `recorder.py`) and
  its tests; RECORDING.md; `apps/low_flow/LOW_FLOW.md`, low_flow's document (the comparison).
  Check: unit tests (a set without points does not count; the source frame written and read), then the runs and their
  table.

## Open

- deep_flow's motion smoothing to be retuned by eye: since the view takes the frame's own lens (0b55b0ae) its x/y
  metres are about 1.66x larger live, and the 1€ smoothing opens on the larger of the x/y and z speeds, so its
  `z.rest_speed` and `z.halving_speed` sit differently against the x/y motion (Flow Fluid3D, 2026-11-28)
  **(deduction)**. The view's metres themselves are exact **(seen: checked level and at 30° tilt)**.
- deep_flow's view metres against a measured distance: not checked. The view takes the field of the picture it
  shows, which the IMU's tilt correction fits to the frame: 108.7° live on 2026-11-28 and 82.2° on the
  20261112-125832_measure_v2 replay, where the lens gives 79.4° and the settings said 80 **(seen)**; the live camera
  then reads about 30° from level **(deduction from the fitted picture)**.
- The OAK4 is to run standalone, as an OAK App **(site fact)**. Depth alignment then needs a home: `ImageAlign` is
  the only alignment on the camera and fattens near objects ([Depth](oak4/OAK4.md#depth)), and its firmware cannot be
  changed. The options are to keep sending raw depth with its `DepthAlignment` to a PC that runs `DepthAlign`, or to
  run the same reprojection as a host node on the camera's CPU, whose speed for 144,000 points a frame has not been
  measured. A Script node is too slow for it **(deduction)**. Nothing to do until the OAK App is planned; its first
  step then is that measurement.
- Topic N's comparison with more players (2 and 3), after the 1-player results, by Matthias's word.
- A grey OAK4's device warp does not start on RVC4, so it delivers no frames (OAK4 Pro W, depthai 3.12.2:
  "Unsupported interpolation type: -1" without an interpolation, "WRAP: Assert (hWarp != NULL)" with BILINEAR)
  **(seen)**; no app runs one. E6 waits for it: a grey OAK4 with depth drops every depth frame, as `DepthFrames`
  takes the lens only from an NV12 frame **(seen)**; the depth is to be aligned to the grey frame from its own
  intrinsics (Matthias, 2026-11-27), checked by an OAK4 probe in grey with depth: depth frames arrive,
  `dropped_depth` stays 0. The grey OAK4's Straighten (its `warp` group, `oak4.Camera(warp=...)`) and its factory
  lens (the IMX586's `fx` as the equidistant focal, checked by its open log **(deduction)**) are built but not run
  on a device.
- white_space's seams with each unit's own lens, compared by eye with the shared lens before (Matthias). Unit F124's
  lens reaches 61.3° left of its center, so at `fov` 127 its left edge near the horizon is about 22.5 px black
  (open log, 2026-11-27) **(seen)**; whether that shows at its seam, and whether `fov` or the overlap answers it,
  is open.

- A camera whose device stores no lens (Vimba, webcam) hands on its frames without one **(seen)**; smile needs
  only their picture. When an app needs geometry from such a camera, its lens is typed once in that camera's own
  settings, from the lens's datasheet or a calibration, and travels with the frame as an OAK's does.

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
- Prefer a PC stage for every stage a camera runs on its device, depth aside (N3 goes against it on purpose, to compare)
- Use the terms in `.claude/rules/glossary.md`
- Use a `Protocol` for what a consumer needs from a collaborator
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names
- The parts of one capture carry one stamp
- Only the tracker ends a player
- A stage treats a missing value the same whatever its cause
- A stage inside the data pipeline has its own thread only when it blocks or would hold up the others
- Name public data-flow methods by execution timing
- Prefer a description for every field and panel shown to the user
