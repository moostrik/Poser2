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

At `DEVICE` a live color frame goes NV12 (sensor) → BGR (`to_bgr`) → straightened NV12 (the transform, in one pass), and
that NV12 goes to the PC, the detector's resize and each pose crop. Those two write BGR888i, what both models' archives
take, so each converts again, inside its own resize and not as a pass of its own **(seen)**. The warp stays on the
camera (Matthias). The image to the PC comes first: for the flow apps its latency matters most, even over the pose's
(Matthias). At `HOST`, on the grey frame, and for a recording sent straight, the pipeline stays as it is. The checks are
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
  transform misplaces an NV12 frame's chroma **(seen)**. To do: at `DEVICE` `add_camera` requests BGR888i, undistorted,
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

## I. The camera picks its players

The crop Script cuts a crop of every NEW or TRACKED tracklet (`pose_crop.py`), so each person in view costs a pose, a
4th as much as the 3 players **(seen)**. On the PC `OnePerCamTracker` picks one player per camera: a newcomer only near
the frame's center, tall enough and with its feet near the bottom, the oldest first; a player kept in a wider band
until lost (`add_*` and `update_*` thresholds, all fractions of the frame) **(seen)**. low_flow runs it too, so it holds
one player per camera whatever `max_players` says, and `CameraPoses` puts the camera's points on that one **(seen,
`apps/low_flow/main.py`)**. With no round trip to the PC, the choice of whom to pose has to be made on the camera,
before the crops (Matthias, 2026-11-30).

- **I1. One picker, written once.** Problem: the choice is one player per camera, held in `OnePerCamTracker`'s methods,
  and cannot run on the camera. To do: a plain function in `modules/tracker` that takes the held slots, a frame's
  tracklets and the gates and returns the slots: up to `max_players` per camera, each held by one track; a newcomer
  takes a free slot only inside the pick-up area (age, height, feet near the bottom, x range: today's `add_*`), the
  oldest first, ties to the one nearest the area's center, then to the lowest device id; a held player keeps its slot
  anywhere in the hold area (today's `update_*`) until lost. Plain arithmetic, as `crop_rectangle`, so its source runs
  in a Script. `PerCamTracker` (`per_cam_tracker.py`, `PerCamTrackerSettings`) holds it and replaces
  `OnePerCamTracker`, with `max_players` slots per camera (fixed structure, through its constructor); hd_trio and
  deep_flow give it 1 and pick as today. Renamed with it in the same step: the three apps' wiring and settings classes,
  its tests, and `TRACKER.md`'s table. Its tests: 1, 2 and 3 players and a 4th person, slots that follow their person
  when two swap sides, and today's one-player cases unchanged. Rule: "Inside a package, code that does the same is
  written once".
- **I2. The camera crops only the picked players.** Problem: every person in view is cropped and posed. To do: the oak4
  backend imports the picker from `modules/tracker` and puts its source into the crop Script, as it does
  `crop_rectangle`; the Script keeps its own slots, crops only the slotted tracklets and names each crop's slot in the
  crops' list. The gates are the tracker's settings: they reach the Script at start and on each change, as a message
  on an input of its own (a `bind` that reacts to the panel, never runtime data). All tracklets still go to the PC
  unfiltered: `PanoramicTracker` needs them. Not verified: that a Script takes a config message on a second,
  non-blocking input without delaying its frames **(deduction from the inputs it has now)**.
- **I3. One decision per chain.** Problem: two pickers, the camera's and the PC's, could pick differently from the same
  tracklets (another start, a message dropped on one side), and a player picked on one side only gets no pose or a
  pose nobody shows **(deduction)**. To do: `KeypointJoin` puts each crop's slot on its tracklet as its `track_id`, and
  with the camera's poses the PC tracker takes those slots and does not pick itself; with the PC's poses it picks with
  the same function. Rule: no redundant parallel systems.
- **I4. The areas on the camera's monitor.** Problem: the gates are numbers on the panel, and nobody can see where a
  newcomer is picked up. To do: the layer that shows the inference frame, low_flow's and deep_flow's, is called
  `camera` (its enum member, its settings and panel name, its class, the settings files; `InferenceFrame` keeps its
  name) and draws the pick-up and hold areas over the frame, with a switch in its settings (`areas`); the areas are a
  `Draw` of the tracker's in `modules/render`, as two apps use it.
- **Checked:** fed, white_space 3_person_long (2 to 3 players) through low_flow's camera chain at `max_players` 3:
  each player keeps one slot, the slots follow their person, and points arrive for the slotted players only; deep_flow
  -sim 20261112-125832_measure_v2 picks its one player as today. A 4th person in view needs a recording that holds one
  **(none known)**. No timing.

## Open

- One measurement, after the remaining camera work (Matthias, 2026-11-30): the points finished on the camera
  ([OAK4.md](oak4/OAK4.md#pose-chains)) and topic G, fed at 50 fps with 3 players, l and m, and live at `DEVICE` for
  the sensor's BGR. Checked: the image's arrival on the PC in ms against the runs before (fed, l, 14.5 to 17.5
  **(seen)**; live 39.3 at 60 fps **(seen)**, but from before the warp went to the GPU **(deduction, from its date)**, so
  the live comparison also needs a run of the code before G), with and without the models beside it; the points against the PC's, 0 drops, the pose's arrival
  in ms against the w8a16 runs before (l 29.4, m 20.8) and the camera's CPU; and the crop's time split, at the sustained and the default profile: the NPU's own time from the device's DEBUG log ("NeuralNetwork inference
  took", **(seen)**) against the crop's, which also holds its ImageManip, its waits and the input's conversion. Qualcomm AI
  Hub lists RTMPose-m at 1.75 ms on this chip's NPU, the round trip here is 4.1 to 4.6 ms a crop **(research)**; no rebuild
  follows from it. The numbers go in `OAK4.md`.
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
