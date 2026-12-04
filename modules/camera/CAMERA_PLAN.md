# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by perception, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

Each topic below states what it solves, whose problem it is and how; they are discussed one by one, in this order.
A and B are built as one step: A alone breaks health's and the draw's reads. A topic is built only on Matthias's go.

## A. Each camera is built of parts that carry their own readings

**What it solves (seen):** the readings are a bag beside the settings: `CameraReadings`, `RigCameraReadings`,
`OakReadings` and `DepthReadings`, a `readings` group on each camera, each the union of what any camera of its kind
might measure (`poses_fps` on the OAK-D, which never adds poses, reads 0). `CameraRates` is the same bag for the
rates: one record each for video, depth, tracker and poses on every camera, and it writes the computed rates straight
into the readings, keeping none. `DepthReadings` is a mix-in deep_flow composes itself
(`_DepthCameraReadings(DepthReadings, OakReadings)`; also `scripts/oak4_probe.py` and the tests), and `CameraRates`
writes the depth's rates only where the app mixed it in (`isinstance(readings, DepthReadings)`).

Code reads the bag back to work with, though a `Field.READ` value is for the user: `CameraHealth` (`running`, the four
rates, tilt and roll), the OAK4's `_frame_readings` and `_imu_callback`, the OAK-D's `_video_callback` and
`_follow_imu` (each frame's tilt and roll, and the roll for the correction), replay's `_update_tilt` and
`mount_deviation()`, `CameraReadingsDraw`, and the OAK4's lens log (`fov_factory`, right after writing it). The other
readings (the latencies, `tracklets`, cpu, memory, temperature, link) are written for the user and read by no code.

`fov_factory` is a leftover: the field of the unit's own lens, shown so a person could check by eye that a unit has
the wide lens (white_space's CALIBRATION.md). The open log prints the same number (`lens_report`), and the OAK-D
already compares the asked `fov` with the lens's reach at the open and warns (`lens_reach_report`).

**Bug (seen):** `MountReadout` holds only the raw tilt and roll, before the IMU's zero offset is taken off, and writes
the offset ones into the readings only. The OAK4's `_imu_callback` takes the raw tilt it returns and the offset roll
from `readings.roll_measured`, so the correction mixes the two sides; that both belong after the offset is
**(deduction)**, from the readings' "less the IMU's alignment". The OAK-D's `_follow_imu` takes the roll the same way.

And `RigCameraSettings.fps` (`Field.INIT`) is the rate asked of every stream of the camera (the OAK4's sensor, stereo
pair, tracker and models; the OAK-D's sensor; the rate health judges by), but named `fps` it reads as one stream's
rate, beside each stream's measured rate.

**Whose:** each part's. A general class is one part that every camera can reuse; each camera has only the parts it
has. The backend's settings class declares its parts; the backend builds one writer per part and hands it that part's
group. The camera's own work uses what its writers hold, never the readings.

**How:**
- A1. Each part's settings class carries its own `Field.READ`s beside its settings:
  - a stream: `StreamSettings`, a small base class of `health` (B), `fps` and `latency`, in that order, written
    once in `modules/camera/settings.py`; the classes of the parts that make a stream extend it;
  - the video: the sensor makes it, so `SensorSettings(StreamSettings)`: the sensor's group on both OAKs. vimba and
    the webcam get a sensor group as well, so every camera's video sits in the same place: vimba's sensor fields move from
    `VimbaCameraSettings` into its `sensor` group, `VimbaSensorSettings(StreamSettings)`: `target_brightness`, the
    exposure, gain and balance fields with their `_used`, `_max` and auto ones, `measure_balance`, `saturation`,
    `hue` and `gamma`; `user_set`, `mirror` and the rate stay on the camera. The webcam gets a
    `WebcamCameraSettings(CameraSettings)` whose `sensor` group is a plain `StreamSettings`. Neither measures a
    latency: NaN;
  - the depth: `DepthSettings(StreamSettings)` on the OAK4;
  - the camera itself: `health` (B) and `running` in `CameraSettings`, and on the OAKs its device's `cpu`, `memory`,
    `temperature` and `link_used` (it meets the OAK4's `link`) in `OakDeviceSettings`, the camera's own class, as
    today;
  - the IMU: `health` (B), `tilt_measured` and `roll_measured` in `ImuSettings`, the `imu` group of
    `RigCameraSettings` (vimba and webcam have none).
  No new group level in the panel: a camera shows its own values, then its sensor, depth and IMU groups, each
  starting with its `health`.
  The four readings classes go, with `CameraSource.readings`, deep_flow's `_DepthCameraReadings`, the probe's and
  the tests' mixes and the `isinstance` checks. The sensors' `_used` readings stay where they are.
- A2. Each part has one general writer, built by the backend for the parts it has:
  - `StreamMeter` (the `FPS` and `Latency` records `CameraRates` wraps today), one per stream: the item's arrival is
    added where the stream's callback receives it, the rate computed at the camera's `update`, written into its
    group's `fps` and `latency`; it keeps its last rate, which the camera's verdict (B) reads. `CameraRates` goes.
  - `ImuReadout` (today's `MountReadout`), the IMU's: it keeps both the raw tilt and roll (Straighten's calibration
    takes these) and the ones less the IMU's zero offset (C), each pair set as one tuple, and writes the offset ones
    into `imu`.
  - The system logger's callback, the device's: it writes `cpu`, `memory` and `temperature` into the device group as
    today; the open writes `link_used`.
  - `fov_factory` goes, with no group: `lens_report` gives its log line only, the OAK4 logs its own number, and
    `lens_reach_report`'s warning stays the check. `scripts/oak4_probe.py`, `test_settings`, CAMERA.md, OAK4.md and
    white_space's CALIBRATION.md follow.
  - The camera keeps `running` itself (vimba gets one beside its thread flag) and writes it into `CameraSettings`.
- A3. The frame's tilt and roll, the IMU's correction and the mount check take `ImuReadout`'s held values; the
  correction takes tilt and roll from the same side. The OAK4 holds a fed recording's tilt and roll itself, replay the
  recorded ones.
- A4. `fps` becomes `requested_fps`, so each stream's measured rate can be `fps` in its own group. Every reader
  follows: the OAK4's and OAK-D's constructors and pipelines, health, replay's constructor, `scripts/oak4_probe.py`,
  the tests, and the apps' shares of `input_fps` (`cam_N.fps` in deep_flow, low_flow and white_space; hd_trio's
  `OakGroup.fps` becomes `requested_fps`, shared as `fps` to its simulator and syncs). vimba's `fps` becomes
  `requested_fps` and stays live. The root's `input_fps` keeps its name.
- A5. Replay writes a played recording's values where it does today, through the same writers: in the rig apps
  (deep_flow, low_flow, hd_trio, white_space) into the live camera's own groups (`running`, its sensor's, depth's and
  IMU's readings), so no new group; smile keeps its `replay` group, whose class (a `RigCameraReadings` today)
  becomes `ReplayCameraSettings` (`modules/recording/replay`): `health`, `running`, a `sensor` group (a plain
  `StreamSettings`) and an `imu` group of the two measured values, all `Field.READ`. Replay gets `status()` as every
  camera (B2). The player's own group (`simulator`,
  `PlayerSettings`) holds no camera readings (Matthias, 2026-12-04).
- A6. The tracker's and the poses' values (`tracker_fps`, `tracker_latency`, `tracklets`, `poses_fps`) are the
  perception chain's, not the camera's: they go from the camera now, with their records in `CameraRates` and
  health's check of them (B3). Their readout is under Open; until it is built they are not shown and nothing judges
  a camera that delivers no tracklets or poses (Matthias, 2026-12-04).
- A7. The uncommitted `CameraState` work on the PC, a flat copy beside these writers with every writer writing
  twice, goes, by name: `modules/camera/camera_state.py` and `tests/test_readings.py` (new files), and its edits in
  `modules/camera` (`__init__.py`, `source.py`, `camera_health.py`, `camera_rates.py`, `oak_device/mount_readout.py`,
  `oak4/camera.py`, `oakd/camera.py`, `vimba/camera.py`, `vimba/control.py`, `webcam/camera.py`, their tests,
  CAMERA.md), `modules/recording/replay/camera.py`, `modules/render/modules/camera/camera_readings_draw.py` and
  hd_trio's and white_space's renders. The other changed files in the working tree are other threads' and stay.
- `Field.READ`s are not saved, so the settings files lose only their empty `readings` keys (deep_flow, low_flow,
  hd_trio, white_space, smile). The saved keys that move: `fps` becomes `requested_fps` (Smile.json; hd_trio's
  studio.json and umu.json), and vimba's sensor fields move into `sensor` in Smile.json. `FrameReadings` (`frame.py`), one frame's recorded values, keeps its name. The tests
  that set the readings to drive a camera (`test_straighten`, `test_camera_pipeline`, `test_frame_readings`,
  `test_camera_health`, replay's `test_camera`) set what the writers hold. A new test shows the correction takes
  tilt and roll from the same side (A3). CAMERA.md follows.

## B. Camera health

**What it solves (seen):** `CameraHealth` judges the cameras from their readings: `running`, `video_fps`,
`depth_fps`, `tracker_fps`, `poses_fps` (`track_rates`), and through `mount_deviation()` their `tilt_measured` and
`roll_measured`. The app tells it which tracks each camera delivers (`depth`, `tracklets`, `poses`, `players`),
though the camera knows, and it judges the perception chain's tracklets, poses and players (`players` on
`tracker_fps`, the tracklets' rate twice). 6eee7337 added `HasMountDeviation`, a half fix: `CameraHealth` still
reads `running` and the rates from the readings. The user wants to see at a glance whether every camera works.

**Whose:** each part judges its own work, as it writes its own readings (A); the camera combines its parts;
`CameraHealth` combines the cameras into the rig's one light. The composite pattern, as ROS diagnostics (each task
reports a status, the aggregator takes the worst) and Vicon's per-camera status icons.

**How:**
- B1. Each part's writer judges its own values against its own request and writes a `health` reading (`Verdict`,
  `Field.READ`) into its own group:
  - a `StreamMeter` given a requested rate: its `fps` within `FPS_TOLERANCE` of it (the video always; the depth
    where the backend asks for it);
  - `ImuReadout`: "bumped", the tilt and roll less the zero offset off the correction beyond `TILT_STEP`; GREEN without a
    reading.
  A part with nothing to meet (the sensor's exposure under auto exposure, cpu, memory, temperature) has no health.
- B2. The backend registers each part it builds with the camera. The camera's verdict: RED not running; AMBER when
  its `link_used` is not the user's `link` (the OAKs, where the user picks one; the link is the camera's own); else
  the worst of its registered parts (GREY counted as GREEN), written as `health` in `CameraSettings`, its first
  field.
  `status() -> CameraStatus` on `CameraSource` hands the camera's verdict, each part's verdict by name, the reason
  (the log's text) and the video's rate, which the draw shows. A webcam's video has no asked rate: GREY. A webcam registers its video only; an OAK4 in deep_flow video, depth and IMU.
- B3. `CameraHealth(sources, settings)` only combines: on the render tick it writes the worst camera's verdict as
  the one total light, `health` (today's `camera`), first in the camera panel and the pinned one, and logs a camera's reason as its verdict turns worse; grey for
  `START_TIME` stays. Its `cameras`, track flags and `track_rates` go; `HasMountDeviation`, `fps_deviation` and
  `mount_deviation()` go; the calls of deep_flow, low_flow, hd_trio and white_space follow. The separate `mount`
  light goes: a bumped camera turns its own light amber through its IMU part, so the total holds it already, and
  the camera's group and the log say why. One health value at each level: part, camera, rig (Matthias, 2026-12-04).
  The apps' pinned bars and settings files follow.
- B4. `CameraReadingsDraw` draws from the camera's `status()`, not its readings; the renders hand it the cameras.
- The verdicts are written once, on `utils.Verdict`, in the part's own file. A test shows the camera's combined
  verdict (not running, another link, the worst part). CAMERA.md follows.

  The draw keeps showing the signed tilt and roll error (measured less corrected), as today; the IMU part's status
  carries it (Matthias, 2026-12-04).

## C. The IMU's zero offset

**What it solves (seen):** the IMU's values are spread: its measured tilt and roll (in `ImuSettings` after
A), its correction's switch and view in `RigCameraSettings` (`tilt_correction`, `view_tilt`), the
device warp's calibration in `WarpSettings` and the IMU's alignment in `ImuAlignmentSettings`, an optional group only
white_space adds (`alignment: Group[ImuAlignmentSettings]` on its OAK-D class), handed to the OAK-D's constructor
(`alignment=`) and on to `MountReadout` and `device_warp_orientation`. The OAK4 passes none to either
(`MountReadout(…, IMU_BOARD_ROLL)`, `device_warp_orientation(…, None, …)`), so an OAK4 unit cannot be corrected. And neither name says what the value is:
"alignment" reads as something done to the camera, "offset" (its name before 9f18e831, `roll_offset`) not whose, beside
`view_tilt`, the installation's offset.

What it is **(seen)**: the tilt and roll a unit's IMU reads when the camera is level (a spirit level showed about
-0.85° roll on three OAK-Ds, -2.25° on the fourth, "probably from a fall", CAMERA.md); subtracted from the IMU's
readings live in `MountReadout` and from the calibration in the device warp at the open. The textbook word is the
sensor's zero offset (zero point or offset error, as tilt-sensor makers name it; drone autopilots set it by a "level
calibration", ArduPilot's `AHRS_TRIM_X`/`_Y` **(research)**).

**Whose:** the IMU's, a part of every rig camera. The group is named after the part, as `sensor` and `depth` are;
how the camera is mounted (`rotation`, `mirror`, `view_tilt`, `tilt_correction`, Straighten) is the straight image's
and stays where it is (Matthias, 2026-12-04).

**How:**
- C1. `ImuSettings` (A1) also holds the IMU's zero offset, as two plain fields, `zero_tilt` and
  `zero_roll` (°, default 0; "Tilt (°) this unit's IMU reads when the camera is level"), on every rig camera. `ImuReadout` takes this group. `WarpSettings` stays the
  device warp's; `tilt_correction` and `view_tilt` stay the straight image's.
- C2. `ImuAlignmentSettings` goes, with white_space's `alignment` group and the OAK-D's `alignment` argument; both
  OAKs hand `ImuReadout` and `device_warp_orientation` the `imu` group, so the OAK4 corrects as the OAK-D does. The OAK4's device warp is its grey path's only, which D3 removes, so C leaves it. CAMERA.md calls it the IMU's zero
  offset.
- The settings files of the apps with a rig camera follow (white_space's `alignment` values move into `imu` as `zero_tilt` and `zero_roll`);
  CAMERA.md and white_space's CALIBRATION.md follow.
- Found in the build **(seen)**: smile's replay `imu` group (A5) takes `ImuReadout`'s values but no zero offset, as a
  recording's tilt and roll were recorded with it off. So the two measured values and `health` are
  `ImuReadoutSettings`, which `ImuReadout` writes and the replay's group is, and `ImuSettings` extends it with the
  zero offset; the backends hand `ImuReadout.update` the offset, read from their `imu` group at each update.

## D. Sensor groups

**What it solves (seen):** one sensor's settings are two sibling groups on the camera. `sensor` (`SensorSettings`;
`OakSensorSettings` and `Oak4SensorSettings` give each OAK's exposure and ISO ranges) holds what a color and a mono
sensor share, the exposure and ISO; `color_sensor` (`ColorSensorSettings`, a plain `BaseSettings`) the white balance
and the image controls. `ColorSensorControl(sensor, color, …)` and `Oak4SensorControl(sensor, color, …)` take both.
The OAK4 has both groups for its one IMX586; hd_trio adds `color_sensor` to its OAK-Ds' class; white_space's OAK-Ds
are mono and have `sensor` only.

**Whose:** the sensor's.

**How:**
- D1. `ColorSensorSettings(SensorSettings)`: the sensor's settings, plus the white balance and the image controls.
  Each OAK has one sensor group, named `sensor` on every camera; its class says the kind (Matthias, 2026-12-04):
  `sensor: Oak4SensorSettings(ColorSensorSettings)` on the OAK4; on the OAK-D `sensor: OakSensorSettings`
  (white_space, mono) and `sensor: OakColorSensorSettings(OakSensorSettings, ColorSensorSettings)` (hd_trio), the
  ranges' class first, checked in a settings test. `ColorSensorControl` and
  `Oak4SensorControl` take the one group; the OAK-D picks `ColorSensorControl` for a `ColorSensorSettings`.
- D2 (built with D1, as one step). The cameras' `color` field (`Field.INIT` bool) goes on both OAKs: the sensor group's kind says which sensor
  gives the video, a `ColorSensorSettings` the color sensor, else the mono one, so the two cannot disagree. On the
  OAK-D `add_sensor` picks the socket from the group's kind; the field goes from `OakCameraSettings` and hd_trio's and
  white_space's `OakGroup` and its share, and every reader of `color` takes the group's kind **(seen)**: `oak4/camera.py`; the OAK-D's camera, pipeline and
  clip input; hd_trio's `main.py` (`color_sensor=`), its and white_space's `OakGroup.color` and `_cam_share`;
  white_space's and low_flow's `main.py`; and six test files.
- D3. On the OAK4, `color` picks color or grey frames off the one IMX586 (`add_camera`, both on `CAM_A`), a format,
  not a sensor; no app sets it False, only `scripts/oak4_probe.py --grey` asks for grey **(seen)**. The grey path
  goes: the GRAY8 output and its device warp in `add_camera`, the branches on `self.color` in `oak4/camera.py`, the
  grey cases of `check_placement` and `require_resolution`, the probe's `--grey`, the grey frames' tests
  (`test_frame_flags`, `test_frame_size`, `test_refusals`, `test_straighten`) and low_flow's
  `delivered_size(cam.color, …)`. Given a sensor group that is not a `ColorSensorSettings` the OAK4 refuses at open, logged as "mono video is not built on
  the OAK4"; the mono sensor is in Open.
- The settings files move `color_sensor`'s fields into `sensor` (deep_flow, low_flow, smile, hd_trio);
  white_space's `sensor` stays; every OAK app's `color` key goes. The probe and the tests
  (`oak_device/tests/test_sensor_control.py`, `oak4/tests/test_control.py`) take the one group.

Check, each topic: the unit tests of `modules/camera/tests`, `oak_device/tests`, `oak4/tests` in `.venv`,
`oakd/tests` in `.venv-oakd` and `modules/recording/replay/tests`, as far as the topic touches them; pyright in both
venvs.

## Open

- **Perception readout for one or many cameras.** Problem **(seen)**: the tracker and pose rates sat in each
  camera's readings (A6 takes them out), and perception shows no rate of its own outputs that works for several
  cameras. Proposed: one readout per perception output (tracklets, poses, segmentation), each `fps` and `latency`,
  the worst camera's, written the same by both pipelines: the camera pipeline from meters at the chain's callbacks,
  the PC pipeline from its own steps; first check the overlap with the timings panel's step averages. Question: nothing
  judges a camera that delivers no tracklets or no poses (`PerceptionFrameJoinSettings` and `PosePipelineSettings`
  have rates and latencies only); does perception get a verdict of its own, on the tracklets' rate against
  `requested_fps`?
- A "level" button for the IMU's zero offset (C), as drone autopilots do it (ArduPilot's "Calibrate Level"): with the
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
