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

## E. The camera's pose chain gets faster

Today, fed `20261112-130105_show_v2` at 50 fps with RTMPose-l on both chains, the camera's points arrive 48.5 ms
after the frame's send, the PC's 21.4 ms; the camera's warp takes 12.8 ms against the PC's 1.2, its YOLO and pose
take about what the PC's do (4.3 and 8.1 ms) (OAK4.md) **(seen)**. The steps below come from the OAK4 research
(`/mnt/project-files/oak4/OAK4 on device pose pipeline.md`, with its sources); what they say of depthai's code is
**(seen there, not yet in ours)**. E1, E3 and E5 are the pipeline we want: they are built and kept, their numbers
measured with D2's probe run; one that is slower, or whose points leave D1's 2 % of the PC's, is fixed at its cause. E2 is
a measurement and the fix it finds. E4's runtime and power settings are an A/B, kept only where they measure faster.

- **E1. The warp runs on the GPU.** Problem: the warp is the camera's slowest step, and the camera's CPU is 36 % at
  `DEVICE` against 10 % at `HOST` (OAK4.md) **(seen)**, so the perspective seems to run on the CPU
  **(deduction)**. To do: set the GPU backend on both warp nodes in `color_warp.py` (`Backend.HW` in depthai 3.12.2 **(deduction)**,
  checked at the build). Check: the warp's
  duration and the CPU, D2's run.
- **E2. Where the other 13 ms go.** Problem: warp, YOLO and pose plus the plain frame's trip add up to about 35 ms,
  the points arrive at 48.5 **(seen: the sum; that the rest is waits is deduction)**. To do: D2's per-node times
  read for the waits of the sync, Script, crop and gather nodes; the node that waits longest is fixed where it waits.
- **E3. The pose crops with the tracker's box and does not wait for YOLO.** Problem: the camera's pose waits for
  that frame's YOLO, the PC's crops the tracker's predicted box and does not **(seen)**. To do: the crop takes the
  tracker's last box (depthai-nodes `FrameCropper` without waiting for a config), `GatherData` without keeping
  order and with about one frame's timeout; `GatherData` and `KeypointJoin` pair the crops with the tracklets by
  track id, as YOLO's boxes of the same frame no longer come with them **(seen: they pair with `persons.out` today)**;
  OAK4.md's pose-chain section follows. The RVC4 tracker gives the previous frame's matched box, not a prediction, so
  a new player gets its first pose a frame later; a prediction is added only if the points suffer.
- **E4. The NPU runs at full speed.** Problem: the networks run with depthai's default runtime settings **(seen
  there)**. To do: an A/B of `runtime` `dsp`, `performance_profile` `burst`, `priority_hint` `high` on the pose,
  and the OS power profile `sustained_nn_heavy`, set by the backend at open, or left out if it can only be set by
  hand on the camera; each kept only where it measures faster.
- **E5. 2 and 3 players.** Problem: three RTMPose-l crops at 8.1 ms are about 24 ms of NPU a frame, over a
  60 fps frame's 16.7 ms **(deduction)**. To do: RTMPose-m Body7 256x192, exported from mmpose's checkpoint with
  the mean and std inside the model, as the camera's model for more players; the PC app keeps l, and runs m only
  to compare. Checked on a hd_trio or white_space recording with 2 and 3 players, fed with its own lens; whether
  one exists is **(not known)**, the flow recordings hold one. Without one, m is checked on the 1-player recording
  and the 2 and 3 player run waits for such a recording.

## Open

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
- Read `time.perf_counter()` for every stamp and duration
- Only the tracker ends a player
- A stage treats a missing value the same whatever its cause
- A stage inside the data pipeline has its own thread only when it blocks or would hold up the others
- Name public data-flow methods by execution timing
- Prefer a description for every field and panel shown to the user
