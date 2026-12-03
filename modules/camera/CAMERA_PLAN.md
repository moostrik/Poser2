# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by perception, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. The OAK-D's orientation

- **A1. Each camera keeps what it corrected for; the camera light asks it.** Problem **(seen)**: `tilt_corrected` and
  `roll_corrected` are readings that copy what each camera's own correction holds (the OAK4's and replay's
  `TiltCorrection`, the OAK-D's `mount_config`), and they are how two components talk: the OAK-D's `_follow_imu` reads
  `tilt_corrected` back as its own memory, and `CameraHealth`'s mount check (`mount_deviation`) reads both from the
  readings. Settings connect the user and a component, not two components. To do:
  - The OAK-D keeps its correction in itself (`mount_config`, as the OAK4's `tilt_correction`); `_follow_imu` reads
    that. `straighten.py`'s `device_warp_orientation` stops writing readings.
  - Each camera answers its mount deviation itself, the measured reading less its correction, NaN without either; a
    `Protocol` in the contract says what `CameraHealth` needs, and the apps hand `CameraHealth` their cameras for the
    mount check (deep_flow, low_flow, hd_trio, white_space `main.py`). `tilt_measured` and `roll_measured` stay.
  - The two fields go from `RigCameraReadings`, with every write (oakd, oak4, oak_device, replay), the tests,
    CAMERA.md and white_space's CALIBRATION.md.

  Check: unit tests (camera health, the OAK-D and OAK4 pipelines, Straighten, replay); every settings file loads with
  no unknown key.
- **A2. The IMU's offset is white_space's, in tilt and roll.** Problem **(seen)**: `roll_offset` sits alone on the shared
  `RigCameraSettings`, so it is in every app's camera panel. Only the OAK-D's device warp reads it
  (`oak_device/straighten.py`, `mount_readout.py`); on the OAK4 (deep_flow, low_flow, smile) it does nothing. Only
  white_space sets it (−0.7 to −2.2° a unit); hd_trio's are all 0. It has no tilt, so a unit whose IMU sits off in
  tilt straightens to a wrong horizon, and `view_tilt`, the installation's wanted tilt for all four, cannot fix one
  unit (Matthias). To do:
  - `ImuAlignmentSettings` in `oak_device`: `tilt` and `roll` (°, what this unit's IMU reads when the camera is level;
    number boxes, no min/max). The OAK-D `Camera` takes it as `alignment: ImuAlignmentSettings | None`, beside `warp`;
    None is 0 and 0.
  - `calibrated_orientation` and `MountReadout` subtract both; `tilt_measured` and `roll_measured` follow, their
    descriptions naming the alignment.
  - white_space's cameras each get an `alignment` group, passed in its `main.py`; its `public.json` and `studio.json`
    carry the roll values over, tilt 0. hd_trio passes none.
  - `roll_offset` goes from `RigCameraSettings` and every app's settings files; CAMERA.md, the `imu.py` comment and
    the tests follow.

  Check: unit tests of the orientation, Straighten and the mount readout; every settings file loads with no unknown
  key; at tilt 0, white_space's warp is the same as before for the same values.

## Open

- On location, hd_trio (OAK-1 W, IMX378 at `P1080`): the lens intrinsics are asked at the mode's size from the full sensor
  width, while the 1080/4K modes read the middle 3840 of 4056 columns, so the focal is about 5 % short **(deduction)**. Fix:
  ask the intrinsics for the part of the sensor the mode reads (the call's crop corners). Check at the first open there:
  the `lens:` line reads about 92° and a straight edge stays straight.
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
- The camera pipeline stays fixed
- A value derived from pose data, a threshold on it included, is the pipeline's and so are its settings
