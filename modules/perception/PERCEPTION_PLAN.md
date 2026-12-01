# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## A. Names

- A1. `StagingRing` (`preprocessing/staging_ring.py`) is renamed after what it is, a pool of staging buffers taken
  in turn (triple buffering), not a ring buffer: `StagingPool` (`staging_pool.py`). Its module, `ImageUpload`'s use
  (`preprocessing/image_upload.py`) and PERCEPTION.md change with it. Why: it holds `STAGING_COUNT` separate pinned
  buffers per key, takes the next with `slot = (slot + 1) % STAGING_COUNT` and waits for that buffer's copy event
  (`StagingRing.buffer`); a ring buffer is one block with a wrapping head **(seen)**. Check: the perception unit
  tests, an import of each app's main.

## B. The camera's poses come complete

Written 2026-12-01; waits for Matthias' go. Topics A to C are built in the order A1, C1, B1, C2 with C3 as one step, C4.

- **B1. No join makes a pose.** After C1. Problem **(seen)**: the camera sends a pose's box and its points in two
  messages, and `CameraCropJoin` and `CameraPoseJoin` put them together on the PC, over the uploaded image and a crop on
  the GPU nobody reads. A replay takes neither: `RecordedPoses` puts the recorded poses on the players found through the
  crop step. To do:
  - `CameraPoseProducer` (`pose/camera_pose_producer.py`) takes the camera's poses, each with its box (C1), makes pose
    frames of them and hands on the set, on its own thread. It matches nothing. A pose with box None or without points is
    a pose without points.
  - The camera hands a lost frame on as missing: it notes each frame's capture time (`_video_callback`), and at a poses
    message first sends, for each time noted since the last one, the last players with box None and points NaN. Frames
    and poses of one capture carry one stamp **(seen: `CameraCropJoin` matches them by it)**. Cleared at each open. A frame
    whose image was lost too has no time and is left out, as today. Left out on purpose: poses that stop while the images
    go on. The last pose then stays up, where today the players go on as missing after 8 images.
  - `replay.Camera` sends the recorded poses as the same message (`add_poses_callback`), marked straight, at the recorded
    latency and no sooner than the one before: the points put in the frame by their box, a missing one with box None. A
    frame without a poses entry sends none; a jump drops what waits. low_flow's `RECORDED` takes the same way.
  - The camera refuses `TWO_MODELS` where its models' frames are not straight, so `TrackletStraightening` straightens
    tracklets only.
  - Gone: `CameraCropJoin`, `CameraPoseJoin`, their `CropExtractor`, `add_crops_callback`, `CameraCrops`, `RecordedPoses`,
    `CutChoice` with the crop step's `choice`, and both apps' branches for a replay's poses. The crop list stays for
    `SlotJoin`. low_flow's `PC` keeps its pose crop and `set_last_poses`.
  - deep_flow: the producer is the pose pipeline's frame source (`track_ids`, `add_frames_callback`); its perception stage
    and its empty crop step go, as nothing reads them.
  - Documents: PERCEPTION.md (*The camera's poses*; with several cameras the poses need a sync, as a player not in a set
    is reset **(seen: `FilterTracker`)**), RECORDING.md, CAMERA.md, OAK4.md, INPUT_THREADS.md, LOW_FLOW.md; both `stages.py`.

  Check: tests of a lost message, two in a row, poses that stop, a message after a frame noted late, an empty message, a
  reopen, and in a replay a missing, an absent and an empty entry and a jump; `oak4/tests`; both apps' tests; pyright.
  Run, on his go, about 1 minute: deep_flow fed with the OAK4, beside `20261201-190435_DeepMeasurement` by `source_frame`:
  the poses as far apart as two fed passes are, no pose crop cut on the GPU, the pose latency no higher than C1's run.

## C. The interval is the PC model's

Written 2026-12-01; waits for Matthias' go. C1 comes before B1. Decided with Matthias: an interval is only for a model on the PC,
where the camera's rate is above what it can do; the camera poses every frame. Its default is 1; of the settings files,
only low_flow's sets the pose's to 2, for the PC's poses.

- **C1. The OAK4 poses every frame.** Problem **(seen: `pose_crop.py`)**: the crop Script counts turns
  (`number % interval`) from `CropSettings.interval`, and sends a `cut` flag for the frames it skips. To do:
  `CropSettings` loses the interval, `SETTINGS_FORMAT` its last value, the Script its `interval` and its turn;
  `PoseCropControl` binds the padding. With it `cut`, then always true, goes: the head of the crop list (`CROPS_FORMAT`),
  the flag of a gathered pose (`POSE_FORMAT`), `CameraCrops.cut` and the box None it stands for. In its place `POSE_FORMAT` takes the crop's box, normalized to the
  frame, and `CameraPose` has it (`box`), for B1. Both Scripts, as the crop Script reads the poses too, and `unpack_poses`
  change in one commit, as they share the format. Also `camera/tracklet.py`, `camera/source.py`, `oak4/camera.py`. `oak4/tests` (`test_control`, `test_pose_crop`,
  `test_pose_gather`, `test_slot_join`, `test_drop_readings`, `test_frame_flags`) and the joins' tests follow; OAK4.md (the pose
  crop's settings), CAMERA.md. It comes before B1: until then a frame not posed sends an empty message, which without
  the joins resets the players **(seen: `FilterTracker`)**.

  Check: those tests in `.venv-oak4`; pyright. Run, on his go, about 1 minute: deep_flow fed with the OAK4: a pose on every
  frame of a picked player, no drop, the poses as the recording's, each box 3:4 in pixels, as the angles assume.
- **C2. Each model on the PC has its own `interval` and `offset`.** Problem **(seen)**: a model runs every n frames, and
  the value sits on the crop where the model crops (`pose_crop.interval`, `segmentation_crop.interval`, with
  `crop_interval` above it in four apps) and on the model where it does not (`person_detector.interval`, the only one with
  an `offset`). The crop step counts the crops' turns, perception the detector's. The pose pipeline has a copy of the
  interval for its `target_fps` alone. To do:
  - The pose's, the segmentation's and the detector's settings have `interval` and `offset` alike, the offset 0 by
    default. The two fields are written once, and `is_due(index)`, `(index + offset) % interval == 0`, once on the worker.
    `CropExtractor` is given each crop's model and asks it `is_due`, as perception asks the detector; perception stays
    the one count. `CropExtractorSettings` keeps the padding and `max_players`. A frame that is not due is an
    ask of None, as now.
  - `PosePipelineSettings` loses `interval` and `target_fps`: the target of `input` is `fps`, the cameras' rate. low_flow
    on the PC at half speed reads below it, in a badge it does not pin.
  - Recorded poses follow the recording; the setting does not apply.
  - hd_trio: one `interval` and one `offset` above the pose and the segmentation, shared into both, as every mask has its
    pose **(seen)**. low_flow and white_space share nothing: `crop_interval` goes from their groups, and from deep_flow's.
  - Settings files: low_flow's and white_space's `crop_interval` moves to the pose's `interval`, low_flow's
    `segmentation_crop.interval` to `segmentation.interval`, the values each file holds then (seen today: low_flow
    `camera.json` 1, `studio.json` 2; white_space's and hd_trio's hold none); deep_flow's loses `crop_interval`. Apps
    closed first: a running one writes its file over at Save.
  - `test_the_crop_s_interval_reaches_the_pose_pipeline` goes; `test_schedule.py`, `test_crop_step.py` and the pose
    pipeline's tests follow. `oak4_probe.py` follows: its `--interval` is the PC chain's alone, and it wraps
    `crops.process` and reads `pose_crop.interval`.
  - Documents: PERCEPTION.md (the schedule, the crop step), LOW_FLOW.md, SETTINGS.md where it names the value.

  Check: the tests of those; each app's settings files load with no unknown key and the same interval per model as
  before; pyright.
- **C3. The PC's settings in a group of their own, `pc`.** One step and commit with C2, whose settings-file moves go
  straight there. Decided with Matthias, 2026-12-01. Problem **(seen)**: in low_flow what both routes read and what only the PC
  reads sit in one group per model, so on the camera's route half of each does nothing, and nothing says which.
  `pose.enabled` does nothing on the camera, and every file has it on. To do:
  - `perception` keeps, once, what both routes read: `pose_producer`, `person_detector` (the two thresholds), `tracker`,
    `pose_crop` (the padding), `pose` (`pose_model`), and the perception frame join. The camera is given these alone.
  - `perception.pc` holds what only the PC reads, in the order it runs: the models' `model_type`, paths and `verbose`;
    `person_detector` and `pose` (`interval`, `offset`); `segmentation_crop` and `segmentation`, the mask, which the PC runs
    on either route, with theirs.
  - A worker takes two settings objects: the shared one and its PC one (`PersonDetector(thresholds, settings)`,
    `PoseEstimator(pose, settings)`). The shared classes are the ones deep_flow's plan split off,
    `PersonDetectorThresholdSettings` and `PoseModelSettings`. Nothing is shared between groups for it (`share` lists a
    parent's own fields only **(seen)**), so no value is held twice.
  - `enabled` goes from the pose's settings, with its branch in `PoseEstimator.submit`, hd_trio's read of it and the
    scripts' and tests' lines that set it. The mask's `enabled` stays.
  - white_space and hd_trio run every pose on the PC and get no `pc` group (Matthias, 2026-12-01): their two settings
    objects are two groups beside each other, where the one is now.
  - low_flow gets one setup file, as deep_flow has: `setup/settings.json` takes `camera.json`'s values and the pose's
    `interval` 2 of `studio.json`, which only the PC reads; `pose_producer` is the one switch. `camera.json` and
    `studio.json` go. Its `flow/studio.json` becomes `flow/settings.json` (`SettingsStore(default_startup='settings')` in
    `main.py`), with the tests that name it (`test_fluid_settings_file.py`, `modules/render`'s `test_flow_systems.py`) and
    low_flow's default in `model_benchmark.py` and `oak4_probe.py`. `.startup.json` is put on `settings` on this PC.
  - Settings files: low_flow's one, white_space's and hd_trio's move, the values unchanged; `pose.enabled` goes from all.
  - Documents: PERCEPTION.md (*The camera's poses*: "`pose.enabled` does nothing unless `PC`" goes), LOW_FLOW.md,
    OAK4.md (the app's one set of settings). `test_producer_type.py`'s test of the groups' order follows.

  Check: each app's settings files load with no unknown key and the same values in the new places; a test that the
  camera's arguments hold no field of `pc`; the perception tests, `model_benchmark` and `oak4_probe` import; pyright.
- **C4. The runs, on his go.** `-sim`, about 1 minute each: low_flow's one setup file with `pose_producer` `PC` (poses
  every other frame) on `20261130-170446_LowMeasure`, and `CAMERA` (recorded) on a LowMeasure recorded again through the
  OAK4 first, as that one has no poses on every other frame **(seen: 867 of its frames)**; white_space and hd_trio once. Check: the
  perception rate and `Perception frames` as before, the `input` badge of white_space and hd_trio green as before, no
  stage drops more. Owed: low_flow's camera route live, with a player.

## Open points

- The models' GPU order. Every model worker runs on a plain `torch.cuda.Stream()`, so the pose model, the segmenter
  and YOLO share the default CUDA stream priority **(seen: `ModelWorker._prepare`)**; ONNX Runtime and TensorRT run
  their kernels on that stream (`user_compute_stream`, `execute_async_v3`) **(seen)**. Today the order is the CPU's
  submission order only: the crop models first, YOLO last. Where an app alternates the two on the PC, the pose on one
  frame and YOLO on the next ([PERCEPTION.md](PERCEPTION.md#the-perception-stage)), they meet on the GPU only when one runs late. A per-worker `torch.cuda.Stream(priority=…)` would make
  the GPU order follow each app's model order **(deduction, untested)**. The priority follows the order the app
  already lists its models in, the first highest and YOLO last, with no new setting (Matthias, 2026-11-25). A GPU has
  only a few stream priority levels, often two, so two models may share one; check the card's range
  (`torch.cuda` / `cudaDeviceGetStreamPriorityRange`) first **(deduction)**. A fixed order, the models one after
  another, was weighed and not chosen: it loses the overlap on a GPU the pose model doesn't fill, and the next
  image's pose still waits behind a running YOLO **(deduction)**. It is a speed-up: baseline / change / baseline,
  and Matthias's decision.

## The rules it touches

- `CLAUDE.md` Naming: name a concept after what it is in the domain, and use that one term everywhere it appears (A1, C2)
- `CLAUDE.md` Composition and wiring: "Fix a problem where it is made, not where it shows" (B1, C1, C2)
- `CLAUDE.md` Data pipeline: "A stage hands on its items in capture order" (B1)
- `CLAUDE.md` Data pipeline: "A stage treats a missing value the same whatever its cause" (B1)
- `CLAUDE.md` Performance: "Avoid unnecessary copies" (B1)
- `CLAUDE.md` Data pipeline: "A stage that drops an item hands on its result as missing" (B1)
- `CLAUDE.md` Data pipeline: "Only the tracker ends a player" (B1)
- camera.md: "The camera's thread runs only the camera" (B1)
- camera.md: "The parts of one capture carry one stamp" (B1)
- `CLAUDE.md` Settings: "`BaseSettings` subclasses are pure data containers with no runtime side effects" (C2)
- `CLAUDE.md` Settings: "A setting follows the quantity it controls, in a form that is easy to set (ms for a short time, degrees for an angle)" (C1)
- `CLAUDE.md` Settings: "Settings connect the user and a component, not two components" (C1)
- `CLAUDE.md` API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones" (B1, C1, C2)
- `CLAUDE.md` API evolution: "Update all affected call sites in the same change" (B1, C1, C2)
- `CLAUDE.md` API evolution: "Keep settings files in sync with code changes" (C2, C3)
- `CLAUDE.md` Running code: "Run a test of the app or a GPU harness only on the user's go, and only what the plan names" (B1, C1, C4)
- camera.md: "The same setting has the same name on every camera" (C1)
- CLAUDE.md Plans and commits: "A plan step that is checked by a run or a test is one commit" (B1, C1, C2 with C3, C4)
- panels.md: "A settings class mirrors the code it configures: a group for each step, in the order the code runs them" (C3)
