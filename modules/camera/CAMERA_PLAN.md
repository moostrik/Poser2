# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by perception, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. Each app builds its own camera pipeline

A pipeline on the camera is not a sum of its parts: each one is designed, built and tested as a whole, by its app, and
only its stages are shared (Matthias, 2026-12-05). `add_…` adds a stage, `build` builds a pipeline.

- A1. Problem **(seen)**: the PC half of the model stages is written in the `Camera` class, not with its stage:
  `_tracker_callback` and `_crops_callback` (the slot join, the players, the gaps and drops), `_poses_callback` (the
  lost poses) and `_masks_callback` are methods of `oak4/camera.py`, so a pipeline cannot be wired outside that class
  without writing them again.
  Fix, a move: each becomes a small receiver in its stage's file, written once: the tracklets' with their slots
  (`slot_join.py`: join, `CameraPlayers`, gaps, drops), the poses' (`pose_gather.py`, with `LostPoses`), the masks'
  (`player_masks.py`). Each takes its queue's messages and hands on the contract's items; the camera still wires them
  by `ModelPipeline` until A4. No behavior changes. The tests that build a camera to reach them (`test_drop_readings`,
  `test_lost_poses`, `test_frame_flags`) test the receivers.
  Rule: its files each hold one class or one subject; inside a package, code that does the same is written once.
- A2. Problem **(seen)**: where the models' copy is straightened is a second choice beside the model pipeline,
  `reprojection_placement`, though the two go together: every app gives a camera with models CAMERA and one without
  PC, the pose pipelines refuse PC, and only the probe can ask for persons in frames that are not straight.
  Fix: the argument leaves the OAK4's constructor. A camera with a model pipeline straightens its models' copy (the
  color warp), and all its models find is in the straight image; the image goes to the PC as it is, with or without
  models. The refusal of poses on frames that are not straight goes; a panorama (`CYLINDRICAL`) with models is
  refused as today. `CameraTracklets.straightened` stays in the contract, for the OAK-D with its warp on the PC. Call
  sites: deep_flow, low_flow, the probe, `test_refusals`.
  Rule: remove obsolete pathways; update all affected call sites in the same change.
- A3. Problem **(seen)**: fed a recording, the camera turns its Neural Depth off (`depth_model` is OFF with `clips`),
  so the fed pipeline is not the live one: the chip carries less, and a fed run's timings come out better than live
  (with depth the boxes arrive about 5 ms later, **measured** 2026-12-02). A recording is there to test the camera
  as it runs live (Matthias).
  Fix: fed, the Neural Depth stage stays, on the camera's own mono images; the depth part reads its result and drops
  it, and hands on the recording's as today. The depth filters and the IR lights stay unsent when fed, as today.
  Check, on Matthias's word: deep_flow fed its recording, 75 s: no depth or pose lost, the camera's CPU against the
  47 % of the 2026-11-30 probe run (**measured**; that run straightened on the PC, so fed through the color warp
  beside live depth is run here for the first time).
- A4. Problem **(seen)**: the OAK4's pipelines are a menu in the module, `ModelPipeline` (OFF, PERSONS, POSES_L,
  POSES_M, POSES_MASKS_L, POSES_MASKS_M) beside `DepthModel` (OFF and three sizes), which `build_pipeline` joins as if
  any mix works; no app uses it as a menu (deep_flow always POSES_L with depth 480, low_flow POSES_MASKS_L or none,
  smile frames only). `Camera` is the union of every pipeline's PC side: each stage's receiver and control an optional
  member, about 35 branches on which pipeline was chosen, refusals for mixes that do not exist. Luxonis builds per
  app: 83 of the 92 apps in its oak-examples write their one pipeline out, none has a list of variants
  **(seen, github.com/luxonis/oak-examples)**.
  Fix: the camera takes one `CameraPipeline` (a `Protocol` in `oak4`), written by the app, or none.
  - The camera keeps what every OAK4 has, its parts: the device and its retry, the sensor or the clips, the video,
    the IMU, the IR lights, the system readings, the color warp of a camera with a pipeline (A2), and the depth part
    when given a depth group (its meter, health and drops, `DepthFrames`, and a recording's depth beside the clips).
    Each part keeps its settings group on the camera's panel.
  - At each open the camera hands the pipeline the open device's `dai.Pipeline`, the models' copy, the fps and the
    clock offset, its `emit_tracklets` (the contract's callback stays the camera's) and its depth part; the pipeline
    adds its stages, links them, opens its queues and makes its receivers and controls. The camera tells it of each
    video frame (the lost poses follow the video) and closes it with the device. Poses and masks, which the contract
    does not have, are asked from the pipeline's receivers, as a replay's are from `replay.Camera`.
  - deep_flow: `DeepFlowCameraPipeline` in `apps/deep_flow/camera_pipeline.py`, depth with poses: detector,
    suppression, tracker, pose crop, pose model l, gather, Neural Depth 480; the same fed and live (A3).
  - low_flow: `LowFlowCameraPipeline` in `apps/low_flow/camera_pipeline.py`, poses with masks, built only with
    `device` CAMERA; with PC the camera gets no pipeline.
  - smile: no pipeline, `oak4.Camera(settings)` as today. `scripts/oak4_probe.py` writes out the pipelines it probes.
  - `oak4/__init__.py` hands the apps what they build from: `CameraPipeline`, the stages (`add_detector`, `add_nms`,
    `add_tracker`, `add_pose_crop`, `add_pose_gather`, `add_player_masks`, `add_depth`), their receivers and controls,
    the archives' names and the depth sizes.
  - Out of the module: `ModelPipeline`, `PIPELINES` and `PipelineModels`, `DepthModel.OFF`, `build_pipeline`,
    `add_detector_pipeline`, `add_pose_pipeline`, `ModelPipelineOutputs`, `PipelineOutputs`, and the constructor's
    `depth_model`, `model_pipeline`, `detector`, `crop`, `max_players` with their refusals: a pipeline's constructor
    takes what it needs, so a missing group is a missing argument.
  - Tests: the stages' stay in `oak4/tests`, `test_pipeline.py` (the clips' Script, the tracker) and the mono sensor's
    and IR lights' of `test_refusals.py` among them; `test_retry` and `test_clip_input` build the camera with a depth
    group and no menu; `test_model_archives` keeps "each archive is in the models folder". New, one in each flow
    app's tests: its pipeline builds on a mocked `dai.Pipeline` and has the outputs the app reads (tracklets, poses,
    and depth or masks).
  - Documents: OAK4.md and CAMERA.md describe the stages and the `CameraPipeline`, each app's document its own
    pipeline; "pose pipeline" (52085e23) becomes "its pose stages"; perception's TIMING.md names the masks' callback
    where it now is.
  Cost **(deduction)**: deep_flow and low_flow each write the persons and pose stages' links, some tens of lines
  twice; accepted, a pipeline is not shared (Matthias). `replay.Camera` is not touched. The OAK-D keeps its own
  `ModelPipeline` (OFF, PERSONS): two values, no pose and no depth, so no mix to go wrong, and it gets no new stage
  (Matthias, 2026-12-05).
  Rule: its files each hold one class or one subject; prefer composition; remove obsolete pathways. An app
  builds its camera pipeline from the camera's stages.

Check: after each step the unit tests of oak4 and the camera's tests, after A2 and A4 also deep_flow's and
low_flow's; pyright in both venvs. A4 is done only after Matthias's runs: deep_flow live and fed, low_flow on CAMERA
and on PC, and one probe run; no app run without his word.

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
- An app builds its camera pipeline from the camera's stages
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
