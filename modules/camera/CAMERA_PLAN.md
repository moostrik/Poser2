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

Frames go to the camera once (fed, in -sim), and results come back once, each output as soon as it is ready: no step in
between runs on the PC. A join on the PC of results that have arrived (`KeypointJoin`) is fine (Matthias, 2026-11-30).

- **E5. The camera runs l or m, by setting.** Problem: RTMPose-m Body7 256x192 is exported, compiled and measured
  with 1, 2 and 3 players beside l ([OAK4.md](oak4/OAK4.md#2-and-3-players)) **(seen)**, but no chain loads it: the
  camera always runs l. To do: one camera setting picks the pose model, l or m (Matthias: both options), its archive
  named per model as the PC's model setting names its file. The PC's pose model setting gets m back as an option
  (removed earlier), now the same Body7 256x192 as the camera's, in FP16 as its l, kept at least for benchmarking.
  Check: unit tests, and D2's fed run on show_v2 with each model on both chains, the PC's m in FP16 as its l is, so
  the camera and the PC compare model for model in time and points.
- **E6. m's low scores are traced.** Problem: 11 to 25 of m's points a run score under 0.5 on the camera and not on
  the PC, where l loses 0 or 1, and one point lay 17.8 % of the box's height off **(seen)**; the PC's m ran in FP32,
  so FP16 on the camera is one candidate **(deduction)**. To do: the PC's m in FP16 against the camera's on the same
  crops, then the cause fixed where it is made. Check: m's points scored and placed as l's are against the PC.
- **E7. Why the pose costs the camera's CPU.** Problem: the camera's CPU rises with the pose network's time, not with
  the players alone: l 24, 30, 40 % with 1, 2, 3 players, m 24, 29, 25 %; the sustained profile raised it from about
  17 to 23 % **(seen)**. Candidates: the runtime waiting on the NPU by polling, and the conversion of the crop to float
  input on the CPU, which grows with l's 2.25 times larger input **(deduction)**. To do: per-node CPU from depthai's
  pipeline debugging and the system's per-process load, then the cause fixed where it is made (an 8-bit input, a
  waiting mode), kept if the points stay within 2 % of the PC's.
- **E8. The chain with the sensor running.** Problem: every number of topic E is fed, with no sensor, no depth and no
  IMU on the camera **(seen)**; live they share its CPU, GPU and memory. No player is at the studio **(site fact)**, so
  the sensor runs live with depth and IMU as low_flow's live settings ask, while the pose chain is fed the
  recordings as before, in one pipeline. Check: the arrivals and the CPU against the fed runs, l and m, 1 to 3 players;
  a live run with players waits for one.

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
