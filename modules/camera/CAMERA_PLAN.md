# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by perception, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. Leftovers after the readings build (package scan, 2026-12-04; proposals)

Each step states what is wrong today **(seen)** at deep-flow 95678a48, and the rule it breaks.

- A1. The stages that pose on the camera have two names, "two-model chain" in 6 places (`oak4/camera.py`
  `_tracker_callback` and a section header, `slot_join.py`, `pose_crop.py`, `pose_gather.py`, `player_masks.py`,
  `tests/test_slot_join.py`) and "pose chain" elsewhere (`ModelChain`, `add_pose_chain`, OAK4.md), while the glossary
  calls stages that hand items on a "pipeline". All become the "pose pipeline" (`ModelChain` becomes
  `ModelPipeline`, `add_pose_chain` `add_pose_pipeline`, every reader, test, document and settings key that names
  them follows; Matthias, 2026-12-05). Rule: use no synonyms; use the terms in the glossary.
- A2. `Camera.fps` on both OAKs holds `settings.requested_fps`, while `fps` on `StreamSettings`, `StreamMeter` and
  `CameraStatus` is the measured rate: renamed `requested_fps`. Rule: one word per concept.
- A3. `CameraStatus.mount` is `ImuReadout.deviation` (CAMERA.md: "the IMU's deviation"): renamed `deviation`,
  render's `CameraReadingsDraw` and the tests follow. Rule: use no synonyms.
- A4. `FrameReadings` is built from an `ImgFrame` twice (`oak4/camera.py` `_frame_readings`, `oakd/camera.py`
  `_video_callback`) and the exposure's µs conversion a third time (`oak_device/sensor_control.py`
  `SensorControl.readback`); all read the same on depthai 2 and 3: one `frame_readings` in `oak_device`, used by all
  three. Rule: code that does the same is written once.
- A5. The OAK-D's `_close` leaves its video meter as it was, so its group shows the last latency while closed; the
  OAK4's resets it, as CAMERA.md says (rate 0, latency NaN): the OAK-D resets it too. Rule: fix a problem where it
  is made.
- A6. Text left from the grey path and the depth: `oak4/sensor.py` "Grey is the ISP's luma of the color sensor"
  goes; `oak4/pipeline.py`'s docstring "Neural Depth aligned to the frame" says what `add_depth` does (the left
  camera's view, aligned on the PC). Rule: remove obsolete pathways.
- A7. The OAK4 refuses a non-color sensor group at every open (`_open`, logged, stop), its other refusals are a
  `ValueError` in the constructor: it moves there. Rule: code that does the same is written once.
- A8. The OAK4's constructor builds four `SequenceGaps` that `_setup_chain` builds again at every open; the
  constructor's go.
- A9. `oak4/__init__.py` exports `CameraEnterSettings`, `CameraStaySettings` (used in `pose_crop` only) and
  `DETECTOR_SIZE` (used nowhere); they leave it. Rule: `__init__.py` holds what other packages use.
- A10. One setting, two names: `ColorSensorSettings.denoise` beside `chroma_denoise` (its control `_on_luma_denoise`,
  its text "Luma denoise") becomes `luma_denoise`; vimba's `exposure_max` and `gain_max`, the limit auto may use as
  the OAK4's `auto_iso_limit`, become `auto_exposure_limit` and `auto_gain_limit`. deep_flow's, low_flow's, hd_trio's
  and smile's settings files follow. Rule: the same setting has the same name on every camera.
- A11. CAMERA.md: "A camera without an IMU has no IMU part" is wrong (both OAKs always register their `ImuReadout`;
  a board without an IMU shows a green part with no values), so is `CameraStatus`'s "None without an IMU"; the parts
  table misses `nms`, `pose_crop`, `pose_gather`, `pose_box`, `player_picker`, `player_masks`, `lost_poses`,
  `ImuReadoutSettings` and `named_tracklets`; "Not derived from the mode" writes `track.` for the `tracker` group;
  CAMERA.md's `tracker_fps` and OAK4.md's `KeypointJoin` name things that are gone. Rule: a document describes what is
  built.
- A12. Facts in another component's document or twice: OAK4.md's recorder encoder load and file size tables go to
  recording's document, its "Detector in replay" timing to perception's; CAMERA.md's paragraph on the OAKs' cpu,
  memory and temperature repeats OAK4.md's "Camera load" and goes. Rules: a component is described in its own
  document; state each fact in one place.

- A13. The player picker is written twice, word for word: `oak4/player_picker.py` (it runs stand-alone in the
  crop Script) and `tracker/player_picker.py` (the PC tracker mimics the camera's); nothing keeps them equal. A test
  holds both copies equal (Matthias, 2026-12-04). Rule: inside a package, code that does the same is written once.
- A14. "grey" in the camera's own text: CAMERA.md, OAK4.md, `camera_health.py`, `camera_status.py`, `stream_meter.py`,
  `oakd/clip_input.py`, the tests' docstrings and `settings.py`'s panel description of `health` become "gray";
  `utils.Verdict.GREY` is utils' and stays. Rule: American spelling (glossary).
- A15. render's `CameraReadingsDraw` judges tilt and roll again, each axis against `TILT_STEP`, though the IMU part
  judges "bumped" and sets its own light: the draw colors both signed errors by `status().parts['imu']`, one color;
  `TILT_STEP` leaves the draw (Matthias, 2026-12-05). Rule: fix a problem where it is made.

Check: the unit tests of the packages a step touches and pyright in both venvs.

## Open

- **Perception readout for one or many cameras.** Problem **(seen)**: the tracker and pose rates sat in each
  camera's readings and were taken out, and perception shows no rate of its own outputs that works for several
  cameras. Proposed: one readout per perception output (tracklets, poses, segmentation), each `fps` and `latency`,
  the worst camera's, written the same by both pipelines: the camera pipeline from meters at the chain's callbacks,
  the PC pipeline from its own steps; first check the overlap with the timings panel's step averages. Question: nothing
  judges a camera that delivers no tracklets or no poses (`PerceptionFrameJoinSettings` and `PosePipelineSettings`
  have rates and latencies only); does perception get a verdict of its own, on the tracklets' rate against
  `requested_fps`?
- A "level" button for the IMU's zero offset, as drone autopilots do it (ArduPilot's "Calibrate Level"): with the
  camera set level, one press stores what its IMU reads as `zero_tilt` and `zero_roll`, instead of typing in
  a spirit level's result.
- On location, hd_trio (OAK-1 W, IMX378 at `P1080`): the lens intrinsics are asked at the mode's size from the full sensor
  width, while the 1080/4K modes read the middle 3840 of 4056 columns, so the focal is about 5 % short **(deduction)**. Fix:
  ask the intrinsics for the part of the sensor the mode reads (the call's crop corners). Check at the first open there:
  the `lens:` line reads about 92° and a straight edge stays straight.
- OAK4 video from a mono sensor: `add_camera` on a mono socket, given a mono sensor group; not built
  until an app needs it.
- Rebuild the camera when a start-only setting changes (pose model, fps, ...), without restarting the app.
  Today such values are copied once in the camera's constructor and only a lost camera reopens it.
- One measurement, after the remaining camera work (Matthias, 2026-11-30): the points finished on the camera
  ([OAK4.md](oak4/OAK4.md#pose-chains)) and the image sent unstraightened, fed at 50 fps with 3 players, l and m. Checked: the image's arrival on the PC in ms against the runs before (fed, l, 14.5 to 17.5
  **(seen)**; live 39.3 at 60 fps **(seen)**, but from before the warp went to the GPU **(deduction, from its date)**, so
  the live comparison also needs a run of the code before that), with and without the models beside it; the points against the PC's, 0 drops, the pose's arrival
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
- A `Field.READ` value is for the user: its component writes it, and no code reads it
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
- Only the tracker ends a player
- A stage treats a missing value the same whatever its cause
- A stage inside the data pipeline has its own thread only when it blocks or would hold up the others
- Name public data-flow methods by execution timing
- Prefer a description for every field and panel shown to the user
- A value derived from pose data, a threshold on it included, is the pipeline's and so are its settings
