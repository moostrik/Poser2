# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by inference, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. The camera monitor, the tracker's names and the inference panel

Matthias, 2026-12-01: the camera monitor is hard to read and can't compare pose stages; the tracker's settings have
names in two vocabularies and two units; the inference settings are spread over the camera and pose groups. All
decided with him in the thread (names, colors, A/B, the panel); the flow apps deep_flow and low_flow, and hd_trio
for the tracker's names only.

- **A1. The tracker's settings are `enter` and `stay`.** Problem **(seen)**: `PerCamTrackerSettings` names one
  idea three ways (`add_`/`update_` in the fields, pick-up/hold on the monitor, `lost_timeout` for the time a player
  keeps a slot), `age_filter` counts detector matches while `lost_timeout` counts seconds, and every name ends in
  `_threshold`. The picker is a hysteresis: a strict gate to become a player, a looser one to stay one. To do:
  - Two groups, `enter` (`delay` s, `center`, `height`, `bottom`) and `stay` (`center`, `height`, `timeout` s, at most
    `LOST_TIME`); descriptions as today, units in them. No stay `bottom`: a jump lifts the box's bottom (Matthias).
  - `enter.delay` is seconds, timed by stamps as `stay.timeout` is: the picker keeps each track's first stamp (the
    frame it first appears in) and lets it enter once `now - first` reaches `delay`; the stamp goes when the track is
    REMOVED. No rate is needed, and a skipped detector run does not shift it; the camera's Script keeps the same, beside
    its slots. Old value 3 matches at 50/s is 0.06 s, the new default.
  - `PlayerGates` and `pick_players`/`expired_slots` follow the names; the OAK4's settings message (`pose_crop.py`)
    sends the same values; `player_gates` reads the groups.
  - The monitor's areas are the enter and the stay area (`PlayerAreasDraw`, its docstring and colors' comment).
  - `LOST_TIME`, the device tracker's own time to delete a track, keeps its name: LOST is the tracker's status.
  - Settings files: deep_flow and low_flow `studio.json` and `camera.json`, hd_trio `studio.json` and `umu.json`,
    values carried over (the delay converted at each file's fps). white_space's panoramic tracker is another tracker and stays.
  - Tests (`test_per_cam_tracker`, `test_pose_crop`, `test_control`), [TRACKER.md](../tracker/TRACKER.md),
    [OAK4.md](oak4/OAK4.md#pose-chains), white_space's `machine.py` comment.

  Check: unit tests; each of the six settings files loads with no unknown key and the same gates as before.
- **A2. The camera monitor draws what is asked, by player.** Problem **(seen)**: one switch, `areas`, draws the
  boxes, the areas and the RAW pose together; only RAW can be shown; the camera monitor is one layer, while every flow
  stage has a main and a debug monitor (`monitor_main`, `monitor_debug`) to compare; each area's smallest box is a line
  across it, which reads as a bottom limit; boxes are white (new), green (tracked) and red (lost), the same white and
  green as the areas; deep_flow and low_flow each have a near copy of `CameraMonitorLayer` (low_flow's without depth).
  To do:
  - One `CameraMonitorLayer` in render's `shared`, its depth optional, used by both apps; the two app copies go, and
    one `CameraMonitorSettings` with it.
  - The camera monitor has a main and a debug monitor, as the flow stages: two layers, each with its own group
    `monitor_main` and `monitor_debug` (`MAIN_TINT`, `DEBUG_TINT`), the main panel showing the first, the debug panel
    the second (Matthias: A/B is main and debug).
  - Each group's fields: `show`, `colormap`, `tracklets` (bool), `areas` (bool), `pose` (a stage or off; RAW by
    default).
  - Colors by player (Matthias): a box that is no player is grey; a player's box and pose take the player's color
    from `ColorSettings.track_color_tuples`, as `PoseDraw` does; the enter area thin yellow, the stay area thin cyan.
    A lost player's box stays in its color, dimmed.
  - Each area's smallest box is drawn as a box in the image's center, the area's color, `height` high, standing on the
    image's bottom for enter (as its `bottom` asks) and centered for stay; its width a standing player's, 0.4 of its
    height.
  - `PoseDraw`'s stage is set per frame from its monitor's settings.
  - `TrackletDraw` takes its colors from its owner; the panoramic tracker's compositor (white_space, hd_trio) passes
    today's.

  Check: tests of the area geometry (centered boxes); deep_flow and low_flow in -sim on DeepMeasurement and LowMeasure,
  once, at the end of the topic: each switch draws what it says, and main and debug show different stages side by side.
- **A3. The inference pipeline has its own panel.** Problem **(seen)**: the detector and the tracker sit in the camera
  group, the crop, the pose model and the joins in the pose group, so the pipeline from image to raw pose is in two
  panels and out of its order. To do, in deep_flow and low_flow: a root group `inference` in the pipeline's order,
  `person_detector`, `tracker`, `inference`, `pose_crop`, `pose` (the model), `camera_crop_join`, `camera_pose_join`,
  `inference_frame_join`; the pose group keeps the processing after the raw pose. The pose group's own fields that
  configure inference move with it: `pose_producer`, `max_players`, `model_type`, the model paths, `verbose`,
  `crop_interval`; `frequency`, which the frame join and the pose pipeline both take, goes to the root and is shared
  into both. Shares and every `settings.` path follow; the settings files move their keys; the drop counts go as the
  timings thread's drops cleanup says, whichever is built first.

  Check: both apps start in -sim with each producer, the panel in that order; the settings files load with no unknown
  key; a saved file holds the same values as before.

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
- The camera pipeline stays fixed (A2 sets the OAK4's lost time, decided)
- A value derived from pose data, a threshold on it included, is the pipeline's and so are its settings
