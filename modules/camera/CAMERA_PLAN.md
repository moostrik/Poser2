# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by inference, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. The IMX378's lens in its 1080 and 4K modes

- **A1. The intrinsics are asked for the part of the sensor the mode reads.** Problem: `read_lens_calibration` asks the factory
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

## G. Fewer color conversions on the OAK4

At `CAMERA` a live color frame goes NV12 (sensor) → BGR (`to_bgr`) → straightened NV12 (the transform, in one pass), and
that NV12 goes to the PC, the detector's resize and each pose crop. Those two write BGR888i, what both models' archives
take, so each converts again, inside its own resize and not as a pass of its own **(seen)**. The warp stays on the
camera (Matthias). The image to the PC comes first: for the flow apps its latency matters most, even over the pose's
(Matthias). At `PC`, on the grey frame, and for a recording sent straight, the pipeline stays as it is. The checks are
for correctness only; nothing is timed here.

- **G1. The warped BGR goes to two branches.** Problem: the warp hands out only NV12, so the models convert a frame back
  that was BGR before, with half its chroma gone, and the image shares its output with them **(seen)**. A `send` waits
  for a blocking input that is full, so a slow model could hold the image; the detector's resize leaves its input at
  depthai's default, which is not read **(deduction)**. To do: the transform hands out BGR888i (its output size from 3/2
  to 3 bytes a pixel); one more `ImageManip`, on the GPU, makes it NV12 for the PC; the detector's resize and the crop
  Script take the BGR. `ColorWarpNodes` then has two outputs, the image's and the models', and `build_pipeline` takes
  the two, one and the same where no warp runs. The inputs of both branches hold the newest frame and do not block, the
  crop Script's as now. Live the image then has one pass more than today, until G2 takes one away.
  Fed, a recording is NV12, so `to_bgr` stays and the image has three passes for today's two. Checked fed, on the GPU,
  against the PC's `straight_image`, mount, mirror and tilt as at the warp's own check: every frame back with its number
  and stamp, the image within today's 1.72 levels (1.44 at the median), the boxes and points within today's distance of
  the PC's, the join's drops 0. The points are not expected equal to the bit, as the crops keep their full chroma
  **(deduction)**. Rules: "Prefer the design with the lower latency, measured in the context of the app", "Avoid
  unnecessary copies", "A stage hands on its items in capture order".
- **G2. The sensor hands out BGR.** Problem: live, `to_bgr` converts each frame before the warp, as a perspective
  transform misplaces an NV12 frame's chroma **(seen)**. To do: at `CAMERA` `add_camera` requests BGR888i, undistorted,
  in place of NV12, and the warp is built without `to_bgr`; with clips it keeps it. The image then has the same two
  passes as today, the transform and one conversion, and the models none. Not verified: that the OAK4's Camera node
  gives BGR888i at 992x800, 50 and 60 fps, with undistortion; the Camera node's page names BGR as a type but no limits
  for RVC4 **(research)**. One older measurement speaks against it: "BGR, then `ImageManip`" came 9 ms later on USB than
  NV12 (33.9, 24.9 ms, 720x720), but that path also held the `ImageManip`, so it does not say which part cost it
  **(seen; the cause is a deduction)**. Checked live, once a go names the run: frames arrive at the set rate, NV12 on the
  PC; the picture is today's, by eye and in the straight edges' places; the lens the frames' transformation carries is
  still `read_frame_lens`'s; the exposure region and the exposure's readback are today's. If the sensor does not give it,
  `to_bgr` stays for live too, and G1 stands alone. Rule: "Avoid unnecessary copies".

Questions:

- Does the GPU's turn-taking delay the image? Its conversion shares the GPU with the detector's resize and the crops,
  which depthai runs on the GPU where it can (`AUTO`, **(research)**); no priority among them is known. The end
  measurement answers it.
- Does a frame that the image branch drops live count? Today the drops of the live warp are not counted **(seen)**, and
  with two branches a frame's image and its poses can be dropped apart. Fed, the image's count in `dropped_clips`, the
  models' show in the join. Rule: "A stage that drops an item shows the count to the user".

## H. One NPU call for all players' crops (an experiment)

With 3 players batch 3 and batch 1 of RTMPose-m finish the last crop within 0.2 ms of each other at the median, batch 3 with
the longer tail, with the same points ([OAK4.md](oak4/OAK4.md#three-crops-in-one-call)) **(seen)**: it does not clearly win,
and nothing was built into the chain. The points' arrival on the PC and the NPU's execute time a call were not measured.

- **Afterwards, only if batch 3 clearly wins:** the PC's pattern, one archive per player count (1, 2 and 3), all loaded
  at start, and the crop Script sends each frame's crops to the network of its count; deep_flow keeps batch 1. Planned
  as its own topic then.

## I. low_flow's camera layer shows who is tracked

Today the `camera` layer draws the image and the pick-up and hold areas, but no boxes. The tracker's boxes show only in
the `pose` layer when its frame is CAMERA, so on the camera view you can't see who the camera tracks.

- **I1.** The `camera` layer draws the tracker's boxes (`TrackletDraw`) together with the areas: `cam_id` and the board
  passed through its constructor, alpha blending on, and a redraw when new tracklets arrive (otherwise the boxes lag a
  frame). Check: low_flow -sim on 20261130-170446_LowMeasure shows boxes on the player in the camera layer.
- **I2.** low_flow and deep_flow: the two layers split by stage. The same boxes are drawn in both layers, and the pose layer's
  CAMERA frame mixes what the camera delivered with the pose after the pipeline. The `camera` layer shows what the
  camera delivered: the image (deep_flow's color, depth or both), the tracker's boxes, the areas, and on top the raw
  pose's points (`PoseDraw` at the RAW stage). The `pose` layer shows the pose after the pipeline only, on the crop or
  the view: its CAMERA frame goes, with its settings group and `TrackerCompositor.image`, which only it used;
  `TrackerCompositor` stays for white_space and hd_trio. The setup files lose `render.pose.camera`; a `frame` of CAMERA
  becomes VIEW. Check: low_flow and deep_flow -sim: the camera layer shows boxes and raw points on the image; the pose
  layer has no CAMERA frame and still shows the processed pose.

## J. Camera rotation is a choice of four

Today the camera's rotation setting is called `mount` and takes any number, while only 0, 90, 180 and 270 degrees are
valid. The name says where the camera hangs, not how its image is turned, and the panel lets you type a value that
means nothing.

- **J1.** Rename the quarter-turn field `mount` to `rotation`, as an IntEnum `Rotation` with 0, 90, 180 and 270 degrees,
  everywhere (camera code, settings, panel label, presets, documents, tests, `scripts/convert_recording.py`), and
  migrate the saved setup files to the new key. Derived names that are only about the quarter turn: `mounted_size` →
  `rotated_size`, `mount_reprojection` → `rotation_reprojection`, the probe's `--mount` → `--rotation`
  (`scripts/oak4_probe.py`), the test classes `MountTest` (geometry, oakd) and `TestMount` (vimba), and the test
  methods named after the mount. Names that cover tilt and roll as well stay as they are: the CameraHealth mount
  check (`mount`, `mount_deviation`), `MountReadout` and `MountConfig`. In `Reprojection` (`geometry/reprojection.py`)
  the 3x3 matrix `self.rotation` becomes `self.rotation_matrix`, which frees `rotation` for the quarter turn;
  `camera_rotation()` keeps its name, as it is mount, tilt and roll together, a full rotation. The enum is the
  setting's type only: geometry keeps taking the quarter turn as signed degrees (`int(rotation)`), so the inverse turn
  (-90, -180) stays valid there. Check: the camera tests pass and the deep_flow and low_flow setup files load with the
  same rotation as before.

## K. Remove the one-model chain

Today `ModelChain.ONE_MODEL` (YOLOv8n-pose, 512x288, on the camera) is used by no settings file and was replaced by the
two-model chain with RTMPose; it is a second pathway kept alive in code, scripts, tests and docs **(seen)**.

- **K1.** Remove `ONE_MODEL` everywhere: the enum value and `model_chain`'s description (`settings.py`); `POSE_MODEL`,
  `POSE_ARCHIVE` and their branches and exports (oak4 `models.py`, `__init__.py`, `pipeline.py`); `one_model` (oak4
  `camera.py`); low_flow's `pose/producer_type.py`; `--one-model` (`scripts/oak4_probe.py`); `scripts/oak4_models.py`;
  the tests (`test_model_archives.py`, oakd's `test_camera_pipeline.py`, low_flow's `test_producer_type.py`);
  `CAMERA.md`, `OAK4.md`, `INFERENCE.md` and `LOW_FLOW.md`. The one-model measurement columns and lines in
  `LOW_FLOW.md` and `OAK4.md` are deleted (Matthias). `DETECTOR` keeps working: it is built by
  `add_one_model_chain` and goes through `one_model` too **(seen)**, so both are renamed after what remains, the detector
  chain without keypoints. If `oak4_models.py` has nothing left to download, it goes, with its line in `install.bat`.
  Check: the camera, oak4 and low_flow tests pass; low_flow's `camera.json` and the `DETECTOR` setups load.

## L. One pipeline choice, one set of settings

Today two switches must agree on where the pose pipeline runs (the camera's `model_chain` and the PC's
`person_detector.enabled`); a wrong pair gave the 2026-11-30 deep_flow recording the camera's boxes. The camera also
hard-codes values the PC has as settings (detector confidence 0.5, overlap 0.5, crop padding 0.25, poses every frame),
skips a held player whose track is LOST (the picker crops only NEW and TRACKED), and keeps its own `pose_model` beside the PC's. Both pipelines exist to be
compared, so they must run on the same settings.

- **L1.** The app's `pose_producer` (PC or CAMERA) is the one choice. The camera's `model_chain` setting and
  `person_detector.enabled` go; the app passes the chain to the camera's constructor (PC → OFF, CAMERA → TWO_MODELS)
  and makes the PC detector only for PC; low_flow's `camera_picks` and `require_camera_poses`, which take the
  chain today, are rewritten on the producer. Where the image is straightened is fixed by the app's wiring, not a setting:
  deep_flow on the PC (depth), low_flow where its pose producer runs. In low_flow and deep_flow only; white_space and hd_trio keep
  their switch as it is. `RECORDED` (replay) runs as PC: the camera chain is off. deep_flow's `pose_producer` has no
  CAMERA, so its pipeline is always the PC's.
- **L2.** One pose model setting: the camera reads `pose.pose_model`; `cam_0.pose_model` goes.
- **L3.** The camera reads the PC's settings for crop padding, pose interval, detector confidence and overlap, sent live
  to the camera with the player gates where possible. Detector confidence and overlap: check first whether depthai 3
  lets the detection network's thresholds change while running; if not they are read at start. They sit in
  `oak_device/detector.py`, shared with the OAK-D, which reads the same settings.
- **L4.** A briefly lost player keeps being posed, the crop cut around their last pose, on the camera and on the PC.
  Today the camera skips a player whose track is LOST, and the PC crops a lost player at the tracker's frozen box (the
  last detection on both trackers, depthai source). As in MMPose's real-time pose tracker, the next crop is the box
  around all of the last pose's points plus the crop padding; the tracker's box only when there is no last pose. On the
  camera the crop Script takes the gather Script's last points, on the device; on the PC the crop step keeps each
  player's last pose from the pose producer's callback. The tracker still ends the player. Box prediction (`box_prediction`,
  jitter, level) leaves the flow apps' wiring, panels and setup files (the detector runs every frame); hd_trio keeps it.
- **L5.** `person_detector.resolution` stops being a setting: the resolution is fixed by the pipeline. The setup files
  that hold it lose the key (the build checks which `resolution` keys are the detector's in deep_flow, low_flow,
  hd_trio, white_space and smile).
- **L6.** In the camera pipeline the camera's crops decide the poses. Today low_flow's PC crop step cuts its own pose
  crops from the PC tracker's boxes, and `CameraPoses` puts the camera's points only on those sets: at the PC's interval,
  in the PC's box, not the box the camera cut. The crop Script's boxes message (slot, id, box, stamped with the frame)
  goes to the PC as its own output as soon as the crops are cut, ahead of the points, which today it only sends to the
  gather Script. The PC cuts its pose crops (apps overlay them) at those boxes as they come, and the join puts each
  frame's points with its boxes by capture and slot; a box without points goes on with missing points. The tracklet's box
  stays the tracker's. The segmentation crops are unchanged.
- **L7.** The documents follow: `CAMERA.md`, `OAK4.md`, `INFERENCE.md` and `LOW_FLOW.md` (the chain choice, the shared
  settings, the pose box, the boxes message).

Check: white_space and hd_trio start in -sim (the shared `oak_device/detector.py` changes); low_flow fed 20261130-170446_LowMeasure with its camera setup and with its studio setup; both start from the same
settings; a changed padding or interval changes the camera's crops live; points equal at the old values; frames where a LOST
track still gets points are counted, on the camera and on the PC. The setup files
lose the removed keys.

## Open

- Rebuild the camera when a start-only setting changes (pose model, fps, ...), without restarting the app.
  Today such values are copied once in the camera's constructor and only a lost camera reopens it.
- One measurement, after the remaining camera work (Matthias, 2026-11-30): the points finished on the camera
  ([OAK4.md](oak4/OAK4.md#pose-chains)) and topic G, fed at 50 fps with 3 players, l and m, and live at `CAMERA` for
  the sensor's BGR. Checked: the image's arrival on the PC in ms against the runs before (fed, l, 14.5 to 17.5
  **(seen)**; live 39.3 at 60 fps **(seen)**, but from before the warp went to the GPU **(deduction, from its date)**, so
  the live comparison also needs a run of the code before G), with and without the models beside it; the points against the PC's, 0 drops, the pose's arrival
  in ms against the w8a16 runs before (l 29.4, m 20.8) and the camera's CPU; and the crop's time split, at the sustained and the default profile: the NPU's own time from the device's DEBUG log ("NeuralNetwork inference
  took", **(seen)**) against the crop's, which also holds its ImageManip, its waits and the input's conversion. Qualcomm AI
  Hub lists RTMPose-m at 1.75 ms on this chip's NPU, the round trip here is 4.1 to 4.6 ms a crop **(research)**; no rebuild
  follows from it. The numbers go in `OAK4.md`.
- A recording keeps no slots (`TRACKLET_FIELDS`): replayed on the PC, the tracker picks from the recorded tracklets with
  the same function **(seen)**, from another start than the camera's, so it can pick a person the camera did not pose
  **(deduction)**.
- The camera's pose chain live with players, sensor and IMU running (E8's fed runs had no player before the sensor): once
  one is there.
- Parked (Matthias, 2026-11-30): straightening inside the detector's resize and each pose crop, one resample each,
  so the pose need not wait for the full-frame warp, which stays for the frame sent to the PC. Looked at again if
  the warp still holds up the pose after E1.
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
- The comparison of low_flow's producers of poses ([LOW_FLOW.md](../../apps/low_flow/LOW_FLOW.md)): live, one sanity
  check of about 30 s, once a player is there.
- A grey OAK4's device warp does not start on RVC4, so it delivers no frames (OAK4 Pro W, depthai 3.12.2:
  "Unsupported interpolation type: -1" without an interpolation, "WRAP: Assert (hWarp != NULL)" with BILINEAR)
  **(seen)**; no app runs one. Grey with depth waits for it: a grey OAK4 with depth drops every depth frame, as `DepthFrames`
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
- Prefer a PC stage for every stage a camera runs on its device, depth aside (low_flow's `CAMERA` goes against it on purpose, to compare)
- Use the terms in `.claude/rules/glossary.md`
- Use a `Protocol` for what a consumer needs from a collaborator
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names
- The parts of one capture carry one stamp
- Prefer the design with the lower latency, measured in the context of the app
- Avoid unnecessary copies
- Read `time.perf_counter()` for every stamp and duration
- Only the tracker ends a player
- A stage treats a missing value the same whatever its cause
- A stage inside the data pipeline has its own thread only when it blocks or would hold up the others
- Name public data-flow methods by execution timing
- Prefer a description for every field and panel shown to the user
