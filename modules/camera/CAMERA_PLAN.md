# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by inference, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## Open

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
  `replay.Camera`, which hands on what the recording holds.

## E. The backends' threads and what they hand over

- E1. Problem: an OAK-D whose open fails stops for good, and one whose open raises reopens at once, flooding the log
  (`oakd.Camera.run`) **(seen)**; Matthias sees a dead camera on the panel, also after a Straighten's reopen that
  misses the device **(deduction)**. Do: retry on a `utils.Waker`, as the OAK4 does, with the device's id in each log
  line. Checked by an oakd test of a failed and a raising open, in `.venv-oakd`.
- E2. Problem: an exception while the device is open skips `_close` in both OAKs (`oakd` `_setup_queues` after
  `dai.Device`, `oak4` `run` round `_watch_frames`), so the device stays held and the next open fails
  **(deduction)**; the OAK4 logs only `_warn(f'camera error: {e}')`, no traceback **(seen)**. Matthias sees a camera
  that comes back only after a restart. Do: close in a `finally`; the OAK4 logs the traceback. Checked by a test of
  each OAK whose wait raises: the device is closed.
- E3. Problem: the webcam's thread dies on its first error (`webcam.Camera.run` has no `except`), and its `fps`
  setting does nothing (`CameraSettings.fps`, read only by `oakd.Camera` and `oak4.Camera`) **(seen)**; in smile -wc
  Matthias sees no frames and a control that does nothing. Do: catch per frame; the webcam asks its driver for the
  highest frame rate it offers at its size, with no refusal and no warning (Matthias, 2026-11-27), its measured rate
  staying in the readings (`video_fps`, `video_min_fps`); `fps` moves to `RigCameraSettings`, the Vimba keeping its
  own live `fps`, and smile's Smile.json loses `camera.webcam.fps` (30) **(seen)**. Checked by
  `webcam/tests/test_camera.py` and smile's settings file loading.
- E4. Problem: Vimba's `setup_camera` waits for `UserSetLoad` and `GVSPAdjustPacketSize` in a `time.sleep(0.001)`
  loop that `stop()` cannot end **(seen)**; a shutdown hangs if a command never finishes **(deduction)**. Do: wait on
  the Waker with a timeout. Checked by `vimba/tests` (a command that never finishes, then `stop()`).
- E5. Problem: the OAK4's frame carries the panel's exposure and ISO (`settings.sensor.exposure`/`iso`,
  `oak4.Camera._frame_readings`), not the frame's **(seen)**; a recording's readings hold the request, not what the
  sensor used. Do: `msg.getExposureTime()` and `getSensitivity()`, as the OAK-D; depthai 3's `ImgFrame` having both is
  checked with pyright **(deduction)**. Checked by `oak4/tests` (`test_frame_flags`).
- E6. Problem: a grey OAK4 with depth runs Neural Depth and drops every depth frame: `_depth_alignment` takes the
  intrinsics only from an NV12 frame (`_intrinsics`) **(seen)**; no app runs one today **(seen)**. Do: align the
  depth to the grey frame from its own intrinsics (Matthias, 2026-11-27); OAK4.md, Reading the panel, follows.
  Checked by an OAK4 probe in grey with depth, on Matthias's go: depth frames arrive, `dropped_depth` stays 0.
- E7. Problem: the cameras refuse a group's values that differ from their defaults (`oak_device.set_fields`,
  `require_defaults`: `color_sensor` on a mono OAK-D, `ir_lights` on a device without IR lights) **(seen)**, so an
  app can refuse to start over a leftover value; a value off its default is no sign a person set it **(seen)**. Do:
  the two functions, the two refusals, the clips' "sensor fields set" log line (`oakd/camera.py`) and their tests go;
  with I1 an app gives no group its cameras cannot use; the IR control is built only on a device with IR lights
  (`has_ir_lights`), as today it is always built and logs "IR light not set" on every write to a device without
  them (`IrLightControl._set`) **(seen)** (Matthias, 2026-11-27); `require_resolution` stays. CAMERA.md, The OAKs'
  sensor controls, follows (Matthias, 2026-11-27). Checked by the oakd, oak4 and oak_device tests and pyright in both
  venvs.

## F. Written once

- F1. Problem: `device_id` and `model_path` are declared in both `OakCameraSettings` and `Oak4CameraSettings`
  **(seen)**; a thread changing one forgets the other. Do: one plain OAK settings base in `oak_device`, beside
  `RigCameraSettings`' fields, with only those two; no groups (I1). Each OAK keeps in its own class what means
  something else on it **(seen)**: `resolution` (the same type and refusal, but the OAK-D's is the sensor mode, the
  OAK4's a delivered size on USB beside `ethernet_resolution`), `color` (the OAK-D's picks the color or the mono
  camera, the OAK4's color or grey off one sensor), the OAK4's `link`, `ethernet_resolution`, `depth_model`, and each
  sensor class's exposure and ISO ranges, the OAK-D's leaving `oak_device.SensorSettings`. Settings files keep their
  keys. Checked by both OAKs' tests and each app's settings files loading with their values.
- F2. Problem: both OAK cameras hold the same Straighten (`_calibrate`, `_on_straighten`), the device branch of
  `_set_orientation`, the IMU callback's unpacking, the tracklet conversion (`oak4.Camera._tracklet`, the list in
  `oakd.Camera._tracker_callback`), `_system_callback`'s memory and temperature and the detector's thresholds
  **(seen)**; a fix like E1 is made twice. `geometry.MountReadout` and `IMU_RATE_HZ` write readings that only the
  OAKs use **(seen)**. Do: these move to `oak_device`, the tracklet conversion beside `TRACKING_STATUS` with the
  keypoints optional, as they read the same on depthai 2 and 3 **(deduction: the OAK4's fields)**; `lens_report` is
  I3's. Each backend keeps building its pipeline's nodes and its device list, whose depthai calls differ
  **(deduction, checked while building)**. Checked by the oakd, oak4 and oak_device tests and pyright in both venvs,
  and a white_space -sim.
- F3. Problem: the warp's reprojection from a `MountConfig` is built in `oakd.warp_mesh.warp_reprojection_of` and
  again inline in `oak4.pipeline.add_warp` **(seen)**; a thread fixing the warp fixes one. Do: once, in `geometry`.
  Checked by `geometry/tests` and `oakd/tests/test_warp_mesh`.
- F4. Problem: `MissedItems` repeats `utils.DropWarning` and reads its own `perf_counter` (its one user is
  `inference.pose.recorded_poses`) **(seen)**; two drop warnings to keep. Do: `DropWarning`, with the tick's time.
  Checked by `modules/inference/pose/tests/test_recorded_poses`.
- F5. Problem: `mono_frame_size` and `color_frame_size` are one body, so `frame_size`'s and `mode_size`'s `color`
  does nothing; `oakd.Camera` recomputes `src_size`/`out_size` (`_log_frame_geometry`, `_read_mount_calibration`);
  `oak4.Camera` caches one transformation twice (`_video_transformation`, `_frame_transformation`), scans the devices
  twice in `_open`, and wraps `requested_size` and `_reprojection` **(seen)**; a reader follows three ways to one
  value. Do: one function without the argument, the sizes from `src_size`/`out_size`, one cache, one scan, no
  wrappers. Checked by `geometry/tests`, the oakd and oak4 tests and pyright in both venvs.
- F6. Problem: Vimba's device finding and setup (`CameraSetup`, `NoCamera`, `get_camera`, `setup_camera`) sit in
  `vimba/camera.py` **(seen)**, where the OAKs keep theirs in `device.py`. Do: into `vimba/device.py`. Checked by
  `vimba/tests` and pyright.
- F7. Problem: the vendored binding `vimba/vimbapython/` needs four special cases: the pyright `exclude`, the
  `SKIPPED_DIRS` entries in `tests/test_glossary.py` and `tests/test_layering.py`, and `unittest discover -s
  modules/camera` failing on its import without `VIMBA_HOME` **(seen)**; a thread running the tests trips on it. Do:
  it moves to `vendor/vimbapython/` at the repository root, the Vimba backend importing `from vendor.vimbapython
  import ...`, and the four go (Matthias, 2026-11-27). Checked by the guard tests (`tests/`), `vimba/tests` and
  pyright.

## G. Names, docstrings, tests and documents

- G1. Problem: `source.TrackletCallback` and the tracker's `TrackletCallback[A]` meet in `sort_tracker.py` under one
  name **(seen)**. Do: `CameraTrackletCallback`. Checked by pyright and the guard tests.
- G2. Problem: one thing has two names: the geometry's `fov_h` and `MountConfig.fov_h` for the setting `fov`, the
  attribute `tracklet_fps` for the reading `tracker_fps`, and `self.mount.mount` for a config and an angle
  **(seen)**. Do: `fov`, `tracker_fps`, the attribute `mount_config`. Checked by pyright and the camera tests.
- G3. Problem: the panel's text disagrees with the code: `dropped_tracklets` says "frames dropped without their
  keypoints", `oak_backend`'s error says `oak` and `install.bat oakd`, `CameraHealthSettings`' `mount` and
  `camera_fps` name 0.25° and 5 % beside `TILT_STEP` and `FPS_TOLERANCE` **(seen)**. Do: the description says what it
  counts in the tracklets' words, the error says `oakd` and `scripts\install.bat oakd`, the two descriptions are
  built from the constants. Checked by `tests/test_camera_health` and `tests/test_depthai_backend`.
- G4. Problem: about 15 docstrings hold reasons, measurements and history (`depth_match` module, `KeypointJoin`,
  `add_detector`, `add_imu`, `CameraLink`, `DepthModel`, `oak4/imu.py`, `find_device`, `log_platform`,
  `Oak4SensorSettings`, `oakd.pipeline.model_path`, `oakd.Camera._setup_queues`, `raw_clips`) **(seen)**; a thread
  reads them where CAMERA.md and OAK4.md hold the rest. Do: they move to those documents. Checked by reading.
- G5. Problem: `oakd/tests/test_imu.py` tests geometry, and `oak4/tests/test_host_frame.py`'s `MirrorTest` and
  `CorrectionTest` test the camera's job from before the uploader straightened tracklets, covered now in
  `geometry/tests` and `tests/test_tracklet.py` **(seen)**. Do: the first into `geometry/tests`, the two go. Checked
  by `geometry/tests`, `oakd/tests` and `oak4/tests`.
- G6. Problem: `modules.camera` exports `horizon_row`, `coverage_summary`, `CylindricalReprojection`, `mounted_size`
  and `oak_backend`, which only the package uses **(seen)**. Do: the exports go; `tests/test_depthai_backend.py`
  takes `oak_backend` from its file. Checked by the camera tests and pyright.
- G7. Problem: the documents say what the code does not **(seen)**: CAMERA.md's parts table misses `ClipInfo`,
  `CAPTURE_TOLERANCE`, `straight_image`, `TrackingStatus`, `Projection`, `require_placement` and oak4's
  `depth_match`; it says an OAK-D's frames are straight as delivered and a raw clip warped on the device, both true at
  `DEVICE` only; the clip input warns per size change, not once per size (`_check_size`); `require_model_chain`
  refuses at construction; the OAK4 keeps looking for its device too. OAK4.md says Deep Flow runs `P1080` on USB
  (its `setup/studio.json` has `P800`) and names the depth's `DepthAlign` shader where the uploader runs
  `DepthAligner`. Do: they follow the code; `oak_device` enters the parts table as the code both OAKs share that
  reads the same on depthai 2 and 3, with one paragraph on why: the OAK-D is white_space's and hd_trio's camera on
  depthai 2, new work is for the OAK4, so shared code never binds the OAK4 to depthai 2 (Matthias, 2026-11-27);
  `oak_device`'s docstring says what it is. Checked by reading against the code.
- G8. Problem: `tracklet.straightened_tracklets` lives in the camera; its one caller is the uploader's
  `TrackletStraightening` **(seen)**, as tracklets are straightened in the upload (topic C). Do: it moves into
  `modules/inference/preprocessing`; `CameraTracklets.straightened` stays in the contract. Checked by
  `tests/test_tracklet` and the preprocessing tests.
- G9. Problem: the parts of one capture leave the camera with different stamps **(seen)**: `oak_device.capture_time`
  reads `perf_counter` and depthai's clock anew for every message, so messages of one device stamp get host times µs
  apart; the OAK4 stamps its depth with the depth message's own time, about 0.11 ms from its color frame's (OAK4.md,
  Capture time), where `_depth_callback`'s docstring says the video frame's; both OAKs stamp their tracklets with
  their own `capture_time` call. The camera pairs color with depth itself (`DepthMatch`, the depth's `Sync` node)
  and hands the pairing on nowhere, so five readers outside pair again within `CAPTURE_TOLERANCE`:
  `TrackletStraightening`, `InferenceFrameJoin`, the recorder's `recording_join`, `RecordedPoses` through
  `CaptureStream`, `chunk_readers.first_at`. A thread working on any of them carries the camera's tolerance; nothing
  fails today **(seen)**.
  - Do: every message is stamped by one pure function of its own `getTimestamp` (Matthias, 2026-11-27):
    `capture_time` maps it through one offset per device, `perf_counter()` less `dai.Clock.now()`, read once at open
    (OAK4.md, Capture time: −3 µs, no drift over 90 s) **(seen)**, so one device stamp is one host stamp. Frame,
    tracklets and keypoints of one capture come out equal, as depthai gives them the same `getTimestamp` (OAK4: 5103
    of 5103, OAK4.md) **(seen)**; on the OAK-D that is a **(deduction)**, shown before the step is built by a 30 s
    probe on one white_space OAK-D, on Matthias's go: each video and tracklets message's `getTimestamp` and sequence
    number, and the offset once a second. The OAK4's depth alone takes the stamp of the color frame `DepthMatch`
    pairs it with, as it comes from another sensor, 0.11 ms off **(seen)**. `_depth_callback`'s docstring says what it
    does. A depth whose color frame never came goes on as missing and is counted, as `DepthMatch` counts it today
    (`dropped_depth`). Not one bundle per capture, as the frame would wait about 10 ms on the OAK4 and about 90 ms on
    the OAK-D for its depth and tracklets (OAK4.md, CAMERA.md) **(seen)**.
  - Outside the camera every reader matches by equal stamps: `TrackletStraightening`, `InferenceFrameJoin`,
    `recording_join`; `RecordedPoses` compares two stamps from the recording, equal already **(deduction)**.
    `capture_match.CaptureStream` moves to `modules/utils` as a queue matched by equal stamps, no tolerance; not to
    `modules/inference`, which imports recording, whose join would then import inference back **(seen)**.
    `MissedItems` goes (F4). `CAPTURE_TOLERANCE` stays inside the camera (`DepthMatch`, the `Sync` node) and leaves
    its `__init__.py`. `chunk_readers`' match of another camera's frames within half a frame stays; its `first_at`
    adds the tolerance to that half frame, a term that goes with the export **(seen; deduction: half a frame covers
    it)**.
  - Recordings already hold one stamp per capture: one metadata line a frame with the video frame's stamp, the
    tracklets loaded with it (`chunk.frame_line`) **(seen)**, the float written by `json` exactly **(deduction)**.
  - RECORDING.md names the tolerance and the capture match and follows; the inference and recording threads are
    asked for feedback on their joins' change **(seen)**.
  - Checked by the camera's and the joins' tests, and a run of deep_flow (depth) and white_space (tracklets).

## H. Design

- H1. Problem: `oak4.Camera` is 542 lines with six jobs **(seen)**; a thread finds the depth hand-over among the
  lifecycle, Straighten, the tilt correction, the join wiring and the readings. Do: the depth hand-over
  (`_depth_callback`, `_depth_alignment`, `DepthMatch`) becomes a class of its own, once F2 has taken the shared
  code. Checked by `oak4/tests` and pyright.
- H2. Problem: the OAK4's pipeline learns its model chain from which of `model_archives`' two is None, and
  `PipelineOutputs.mirror_on_host`, made from INIT settings alone, is computed in the pipeline builder **(seen)**.
  Do: the pipeline takes the `ModelChain`, and `mirror_on_host` is the camera's. Checked by `oak4/tests`
  (`test_model_archives`) and pyright.

## I. The app chooses its cameras' groups

Each app shows only what its cameras use, and each value sits where it is made (Matthias, 2026-11-27); the values
an app sets alike on its cameras stay shared from its camera group (`_cam_share`) **(seen)**. A group is a class
attribute and always built; a settings file's key for a group a class lacks is logged and skipped
(`update_from_dict`) **(seen)**. So an app builds its cameras' settings up from small classes.

- I1. Problem: every camera class carries every group, so the panel shows groups an app's cameras cannot use:
  white_space's mono OAK-Ds a `color_sensor`, low_flow's and smile's OAK4 a `depth` with `depth_model` OFF
  **(seen)**; Matthias sees controls that do nothing, and low_flow's file keeps depth values. Do: `sensor`,
  `color_sensor`, `ir_lights`, `depth` (OAK4) stand as classes of their own, and each app's camera class takes the
  ones it uses; the camera gets each group in its constructor, None for one the app does not use, and builds that
  group's stage only when given it (the depth stage and `DepthControl`, `IrLightControl`, the color control)
  **(deduction)**; `depth_model`'s OFF goes, a depth group meaning depth. Callers: `oakd.Camera`, `oak4.Camera`,
  `oak4.pipeline.build_pipeline`'s OFF check, the five apps' settings classes and `main.py`s. Settings files keep
  their keys; low_flow's `depth` key, and the `"depth_model": "OFF"` of low_flow's `setup/studio.json` and smile's
  `Smile.json`, are dropped and re-saved **(seen)**. Checked by the camera tests and each app's settings files
  loading with their values.
- I2. Problem: Straighten and its two stored values sit on every rig camera (`RigCameraSettings`), while they
  calibrate only a warp built on the device; on a color OAK4 the button only logs that it does nothing (CAMERA.md,
  Straighten) **(seen)**; Matthias sees a button that does nothing. Do: the device warp gets its own group,
  `straighten`, `tilt_calibrated`, `roll_calibrated`, given only to a camera whose warp runs on the device (the OAK-D
  at `DEVICE`, the grey OAK4); white_space's and hd_trio's Straighten-all button presses each camera's. Settings
  files: no file holds a calibration today **(seen)**. Checked by the camera tests and a Straighten on white_space
  live.
- I3. Problem: the OAKs' warp uses one lens typed into white_space's settings, the mean of four units (`lens_fov`
  128.9, `lens_center_x` -10.5, `lens_center_y` 10.5), which leaves one unit 1.4° off and a horizon up to 1° off
  (CAMERA.md, The lens) **(seen)**; the show sees it at the seams **(deduction: not seen on site)**. Do: each OAK
  takes its lens (focal, `cx`, `cy`) from its own factory calibration (`read_lens_calibration`, read at each open
  today only to report against the shared lens); the OAK-D opens its device first, reads the calibration, then
  builds and starts the pipeline on it, as the OAK4 does, since today it builds the warp before the device opens
  (`oakd.Camera._open`) **(seen)** (Matthias, 2026-11-27); that depthai 2 starts a pipeline on an open device is a
  **(deduction)**, shown by G9's probe; the three settings go, from the settings, white_space's `_cam_share` and its
  files; `lens_report` moves to `oak_device` without its comparison, the unit's lens staying in the open log. The frame's height comes from `fov` and `view_tilt` alone, the same on every unit, as the camera's
  constructor and white_space's render make it before the device opens (`delivered_height`, `white_space_render.py`)
  **(seen)**. The factory `fx` is the equidistant focal to 0.5 % on the OAK-D's OV9282 (CAMERA.md, The OAK-D)
  **(seen)**; on the grey OAK4's IMX586 it is checked by its open log **(deduction)**. A raw clip is warped with the
  playing device's lens **(seen: no clip stores its geometry)**. CAMERA.md, The lens, follows. Checked by a live
  white_space run, the seams compared before and after.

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
- A document describes what is built; what is not built is in the plan
- Stamp a frame or tracklet message once, where the backend hands it over, with its moment of capture where the
  device reports one, else its arrival
- `oak_device/` holds only code that reads the same on depthai 2 and depthai 3
- The OAK-D gets no new stage on its device
- The parts of one capture carry one stamp
