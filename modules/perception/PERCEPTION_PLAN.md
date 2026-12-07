# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## Owed

- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `device` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).
- LowMeasure holds PC poses, unstraightened, and is to be re-recorded through the OAK4; until then the CAMERA runs feed
  it to the camera.

Open question: should a reader of finished images hear a dropped image as missing? Today neither a queue drop nor a
failed upload wait reaches it **(seen)**.

## B. An engine's batch range checked at load

Each app has its own TensorRT engines, each built for that app's batch (decided 2026-12-07). A model hands its engine the
largest batch it sends, and the engine refuses at load a file that cannot take it. **(seen)**: read in the code;
**(deduction)**: inferred.

- **B1. The TensorRT engine refuses a file that cannot take its model's largest batch.** `make_engine` passes
  `max_batch` to the ONNX engine only (`runner/engine.py`), `TrtEngine.setup` never reads the input profile, and `run`
  ignores what `set_input_shape` returns (`runner/trt_engine.py`) **(seen)**; a batch outside the range ends as a failed
  run, counted as a drop, with no word about the engine **(deduction)**. `make_engine` passes `max_batch` to both
  engines; the models pass None to TensorRT until B3 **(seen)**, and None is not checked. `TrtEngine.setup` reads the
  batch range of its first input: the profile's min and max batch where the batch is dynamic, its one batch where it is
  fixed (low_flow's engines and smile's SCRFD are fixed at 1); every engine has one profile **(seen)**. It raises when
  `max_batch` lies outside that range, naming the engine file, its range and `max_batch`. The raise fails the model's
  setup, which stops the app at start (B2). `run` raises when `set_input_shape` refuses a shape, naming the engine file
  and its range; that ends in the runner's catch of a failed run, a logged and counted drop, now with a message
  **(seen)**. Check: the runner tests build a tiny engine from the ONNX stub with TensorRT's builder, batch range 1 to 2, and are skipped where
  TensorRT cannot be imported: `max_batch` 2 loads, 3 is refused, a run at batch 3 raises.
- **B2. A model that cannot load its engine stops the app at start.** A failed setup, a refused batch range or a
  missing file, is logged by the stage, whose thread then ends (`utils/stage.py`, `_run`); the app runs on without that
  model, its results never come, and every item put to it stays in its inbox **(seen)**. `start` stays as it is and
  returns at once, so the models load side by side, and with the cameras, which take longest. The runner already sets
  `_ready` when its setup is done (`runner/runner.py`, `prepare`) **(seen)**; it gets `wait_ready()`, which waits on it
  or on its setup's end, and raises the setup's error, which the runner stores and re-raises without logging it: the
  stage logs it already. Each model passes `wait_ready()` on. Each app starts its models and cameras as today, in
  today's order, sets `is_running`, and last calls `wait_ready()` on each model: hd_trio `main.py` `start` (person
  detector, pose, segmenter), low_flow `main.py` `start` through its `PerceptionRoute`, which gets `wait_ready()`
  (`perception_route.py`; `PcPerception` waits for its three models, `CameraPerception` for what it loads on the PC
  **(deduction)**), white_space `main.py` `start` (pose), smile `main.py` `start` (face detector). Today a raise from
  `app.start()` leaves `launcher.py` unhandled: the main thread's hook logs it, and no `app.stop()` runs **(seen)**. The
  launcher catches it, logs it, calls `app.stop()`, which closes the cameras as at a normal end, and ends the process
  with `_exit(1)`. `stop` returns at once while `is_running` is false **(seen)**, so `is_running` is set before the
  wait; stopping a render that never ran returns at once (`window/window_manager.py`, `stop`) **(seen)**.
  Check: the person test of a missing file (`test_person_detector.py`, `MissingModelTest`) asserts that `wait_ready`
  raises with the file's name; a runner test that a model's failing setup raises from `wait_ready` and a good one
  returns; a short `-sim` run of hd_trio with its pose engine file renamed, and named back in a `finally`, ends with
  the message and exit code 1, its log showing the cameras stopped. PERCEPTION.md's runner paragraph gets
  `wait_ready()` and the refusal at load.
- **B3. Every model hands its engine its largest batch.** The pose model (`min(max_players, 8)`) and the segmenter
  (`min(max_players, 4)`) hold it already, and pass it for ONNX only **(seen)**; they pass it for both runtimes. The
  person detector takes `num_cams` through its constructor, its largest batch the cameras of one set; its call sites:
  hd_trio `main.py`, low_flow `pc_perception.py`, `scripts/oak4_probe.py`, `scripts/perception_parity.py`, the person
  tests (`test_person_detector.py`) and `tests/test_schedule.py`. The face detector's detection takes 1; its landmarks
  take a `max_batch` through its constructor, 8 in smile; its call sites: smile `main.py`, `online/fake.py`,
  `scripts/crop_faces.py`, the face tests (`test_face_detector.py`). ONNX Runtime pads every run to `max_batch`, so the
  ONNX landmarks run 8 faces each time **(seen)**. Check: the perception tests.
- **B4. Every model warms up at its largest batch.** The person detector and the face landmarks warm up at batch 1
  (`person/person_detector.py` and `face/face_detector.py`, `setup`) where pose and RVM warm up at theirs **(seen)**,
  so a kernel is made while running the first larger batch **(deduction)**. They warm up at their `max_batch`.
  Check: the person and face tests.
- **B5. The face landmarks take no more faces than their largest batch.** Smile's landmarks run one batch of an image's
  faces, with no cap, and its engine takes up to 8 **(seen)**. The face detector cuts the faces at its landmarks'
  `max_batch` and counts the faces it leaves out with a `DropWarning`, as the crop step does; those faces go on without
  landmarks. Check: the face tests.
- **B6. The pose engine is built under the name the app loads.** `tools/models/export_rtm_onnx_to_trt.py` names its
  engines `_b3`/`_b8` in its usage lines and `<onnx>.trt` by default, where the apps load the card's `_fp16` name from
  their own folder **(seen)**; an engine built as the script says is not found. Its `--output` is required and its
  usage lines write `apps/<app>/data/models/<card name>.trt`, as the other three build scripts do. Check: its usage
  lines name each card's file.
- **Check of the topic:** the tests of `modules/perception`, then a short `-sim` run of hd_trio and of low_flow on
  their default recordings: each starts and runs. No app runs before; 5 s between two OAK4 runs.

Rules topic B touches:
- CLAUDE.md Error handling: log exceptions with context; never fail silently (B1, B2)
- CLAUDE.md Composition and wiring: fix a problem where it is made (B1)
- CLAUDE.md Composition and wiring: pass fixed structure (counts known at startup) through constructors (B3)
- CLAUDE.md Concurrency: a stage that drops an item shows the count to the user (B5)
- CLAUDE.md Data pipeline: a stage that drops an item hands on its result as missing (B5)
- app-lifecycle.md Shutdown pattern: stop external inputs and background workers cleanly (B2)
- CLAUDE.md Composition and wiring: clean up in an explicit stop or teardown (B2)
