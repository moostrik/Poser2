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
protocol is `PoseProducer`, and each app's enum of them is its `PoseProducerType`, as `ModelType`.
`PoseSource` does not fit: the glossary's source takes no items, and all three take the crop step's poses. low_flow runs
`DETECTOR` with `person_detector` off **(seen)**, so the camera's YOLO and tracker already are its; new are the
keypoints. Built in this order: N3, N4.

- **N3. low_flow takes the camera's poses.** Problem: the OAK4 can run the poses, and low_flow's user cannot take them
  in place of the PC's, which cost its GPU **(seen)**. To do:
  - low_flow's `PoseProducerType` gets `CAMERA`, and `CameraPoses` with its settings as `camera_poses` in
    `PoseGroup`. The camera keeps its own `model_chain`, visible and saved, which chooses the chain compared:

    | `pose_producer` | Live or fed: `model_chain`, the producer              | -sim on `replay.Camera`                 |
    |-----------------|-------------------------------------------------------|-----------------------------------------|
    | `PC`            | any with boxes (its file: `DETECTOR`), the PC's model | the PC's model on the replayed video    |
    | `CAMERA`        | `ONE_MODEL` or `TWO_MODELS`, `CameraPoses`            | `CameraPoses` on the recorded tracklets |
    | `RECORDED`      | as `PC`, with one warning                             | `RecordedPoses` on the poses track      |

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
