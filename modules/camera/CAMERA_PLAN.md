# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by perception, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. Each app builds its own camera pipeline

The OAK4's pipelines are a menu in the module: `ModelPipeline` (OFF, PERSONS, POSES_L, POSES_M, POSES_MASKS_L,
POSES_MASKS_M) beside `DepthModel` (OFF and three sizes), and `build_pipeline` joins the two as if any mix works
**(seen)**. No app uses it as a menu: deep_flow always builds POSES_L with depth 480, low_flow POSES_MASKS_L or none,
smile frames only **(seen)**. A pipeline on the camera is not a sum of its parts: each one is designed, built and
tested as a whole, and only its stages are shared (Matthias, 2026-12-05). Luxonis builds the same way: 83 of the 92
apps in its oak-examples write their one pipeline out in `main.py`, none has a list of variants, and what they share
is nodes **(seen, github.com/luxonis/oak-examples)**. Two words: `add_…` adds a stage, `build` builds a pipeline.

- A1. Problem **(seen)**: the PC half of the model stages is written in the `Camera` class, not with its stage:
  `_tracker_callback` and `_crops_callback` (the slot join, the players, the gaps and drops), `_poses_callback` (the
  lost poses) and `_masks_callback` are methods of `oak4/camera.py`, so a pipeline cannot be wired outside that class
  without writing them again.
  Fix, a move: each becomes a small receiver in its stage's file, written once: the tracklets' with their slots
  (`slot_join.py`: join, `CameraPlayers`, gaps, drops), the poses' (`pose_gather.py`, with `LostPoses`), the masks'
  (`player_masks.py`); the depth's is `DepthFrames` already. Each takes its queue's messages and hands on the
  contract's items; the camera still wires them by `ModelPipeline` until A2. No behavior changes.
  Rule: its files each hold one class or one subject; inside a package, code that does the same is written once.
- A2. Problem **(seen)**: `Camera` is the union of every pipeline's PC side: it holds each stage's receiver and
  control as an optional member (`slot_join`, `players`, `lost_poses`, `depth_control`, `crop_control`,
  `detector_control`, `depth_meter`), with about 35 branches on which pipeline was chosen and four refusals in its
  constructor for mixes that do not exist; a new pipeline means a new enum value, a table row, a builder and more
  branches in that one class.
  Fix: the camera takes one `CameraPipeline` (a `Protocol` in `oak4`), written by the app. The camera keeps what
  every OAK4 has: the device and its retry, the sensor or the clips, the color warp, the video, the IMU, the system
  readings, the parts and their verdicts. At each open it hands the pipeline the open device's `dai.Pipeline`, the
  frames, the models' copy, the fps, the clock offset, whether clips feed it, and its own `emit_frame` and
  `emit_tracklets` (the contract's two callbacks stay the camera's); the pipeline adds its stages, links them, opens
  its queues and makes its receivers and controls. The camera tells it of each video frame (the lost poses and the
  depth's alignment follow the video) and of each tick, and closes it with the device. A pipeline's parts with
  readings (the depth's `StreamMeter`) are registered in the camera's `CameraParts` by the pipeline. Poses and masks,
  which the contract does not have, are asked from the pipeline's receivers, as a replay's are from `replay.Camera`.
  - deep_flow: `apps/deep_flow/camera_pipeline.py`, depth with poses: detector, suppression, tracker, pose crop, pose
    model l, gather, Neural Depth 480; fed clips, no Neural Depth and the recording's depth beside the frames.
  - low_flow: `apps/low_flow/camera_pipeline.py`, poses with masks, built only with `device` CAMERA; with PC the
    camera gets no pipeline.
  - smile: no pipeline, `oak4.Camera(settings)` as today.
  - `scripts/oak4_probe.py` writes out the pipelines it probes.
  - Out of the module: `ModelPipeline`, `PIPELINES` and `PipelineModels` (the archives stay, by name), `DepthModel.OFF`
    (the sizes stay, `add_depth`'s argument), `build_pipeline`, `add_detector_pipeline`, `add_pose_pipeline`,
    `ModelPipelineOutputs`, `PipelineOutputs`, and the constructor's `depth_model`, `depth`,
    `model_pipeline`, `detector`, `crop`, `max_players` with their refusals: a pipeline's constructor takes what it
    needs, so a missing group is a missing argument.
  - The IR lights are a part of the camera, not of a pipeline: `ir_lights` stays the camera's argument, as today.
  - The recording's depth beside the clips is the clip input's, on when the pipeline says it delivers depth.
  - Tests: the stages' stay in `oak4/tests`; `test_pipeline.py` and `test_refusals.py` go to the two apps' tests, one
    for each app's pipeline (built without a device, as today's). Documents: OAK4.md and CAMERA.md describe the
    stages and the `CameraPipeline`; each app's document its own pipeline; "pose pipeline" (52085e23) becomes "its
    pose stages".
  Cost **(deduction)**: deep_flow and low_flow each write the persons and pose stages' links, some tens of lines
  twice; accepted, a pipeline is not shared (Matthias). `replay.Camera` is not touched. The OAK-D keeps its own `ModelPipeline` (OFF, PERSONS): two
  values, no pose and no depth, so no mix to go wrong, and it gets no new stage (Matthias, 2026-12-05).
  Rule: a general class is a part every user has, never the union of its variants; prefer composition; remove
  obsolete pathways. The camera's rule "A camera's pipeline holds only the stages its settings ask for" no longer
  says who chooses: to the Rules thread, as "its app builds".

Check: after each step the unit tests of oak4 and the camera's tests, after A2 also deep_flow's and low_flow's;
pyright in both venvs. No app run without Matthias's word; his own check after A2: deep_flow and low_flow (CAMERA
and PC) run as before.

## Open

- **Perception readout for one or many cameras.** Problem **(seen)**: the tracker and pose rates sat in each
  camera's readings and were taken out, and perception shows no rate of its own outputs that works for several
  cameras. Proposed: one readout per perception output (tracklets, poses, segmentation), each `fps` and `latency`,
  the worst camera's, written the same by both pipelines: the camera pipeline from meters at the model pipeline's callbacks,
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
  ([OAK4.md](oak4/OAK4.md#pose-pipelines)) and the image sent unstraightened, fed at 50 fps with 3 players, l and m. Checked: the image's arrival on the PC in ms against the runs before (fed, l, 14.5 to 17.5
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
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it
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
