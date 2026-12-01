# deep_flow plan

What is not built in `apps/deep_flow`. **(seen)** is read in the code or a file, **(deduction)** is inferred.

## A. Only the camera's poses

Written 2026-12-01 at 01bc1072; waits for Matthias' go. Decided with Matthias: the PC's way to the poses leaves
deep_flow; the old recordings are not kept working, one without the camera's poses shows none. `modules/perception`
and the PC route of low_flow, hd_trio and white_space stay.

- **A1. One recording with the camera's poses.** Problem **(seen)**: `20261130-170746_DeepMeasurement`, the only one in
  `data/recordings` today, has poses on every other frame (the PC's, **deduction**); both setup files point at
  `20261121-010616_measure_confidence_v2`, which is not there. To do, on his go: feed DeepMeasurement through the OAK4,
  `-sim` on `camera.json` (`crop_interval` 1) with DeepMeasurement as its `simulator.folder` and `replay` off for the
  pass, the recorder on, the OAK4 connected, low_flow closed. A scratchpad script starts the recording at a loop and
  stops it at the player's next jump callback, which comes before the first looped frame **(seen)**, so it holds one
  pass; a few frames at its start and end are lost **(deduction: the recorder opens, frames are still in the OAK4)**.
  After it `replay` is on again, and the new recording is the saved `simulator.folder`. It is recorded first, while the
  old path is there to compare with. Others can be made the same way. Last, after the check passes and with the app
  closed, the old DeepMeasurement moves to `data/recordings/archive/`, which the player does not list **(seen)**.

  Check: the new recording's frames, read from the MKV with the reader of `modules/recording`
  (`pose_recording_probe.py` prints them, and goes in A2): a `pose_latency`, a pose on every frame of a player the
  camera picked, its tracklets; no `source_frame` twice, and no gap between the first and the last; the run logs no
  drops from the recording's start.
- **A2. The PC route goes.** Problem **(seen)**: `main.py` builds up to three ways to the poses and their PC detector and
  OC-SORT trackers by `pose_producer` and `producer_type.py`; the setup in use (`camera.json`, `.startup.json`) takes
  one. The PC's settings are on the panel and do nothing there. To do:
  - `main.py`: no `PersonDetector`, no `OcSortTracker`, no `PoseEstimator`. Live and fed: `TWO_MODELS`,
    `ReprojectionPlacement.CAMERA`, `CameraCropJoin` and `CameraPoseJoin`, the camera's tracklets to the uploader;
    `PerCamTracker(camera_picks=not replaying)`. A replay: `RecordedPoses` on the recorded tracklets. `Perception`
    without a detector; its crop step as today.
  - `pose_producer`, `PoseProducerType`, `pose/producer_type.py` and `tests/test_producer_type.py` go. What is left is
    one boolean, replaying or not. `RECORDED` went with it: it is what `CAMERA` is in a replay, but on PC-detected
    players, a way nobody would pick.
  - `PerceptionGroup`, what the camera or a replay still reads **(seen)**: `tracker`, `pose_crop` (its padding is the
    camera's; its interval stays as it is), the detector's two thresholds, the pose model's choice,
    `perception_frame_join`. The thresholds are a base class split off `PersonDetectorSettings`,
    `PersonDetectorThresholdSettings` (`confidence`, `overlap`), which both take; deep_flow's `person_detector` is that,
    without `interval` and `offset`, the alternation with the pose. `pose` keeps `pose_model`, an `INIT` field, and the
    `width` and `height` of its input, which the PC crop step reads: `PoseModelSettings`, a base class split off
    `PoseEstimatorSettings` the same way. `pose.enabled` goes, the PC model's switch **(seen: nothing else reads it)**.
    `model_type`, `onnx_path`, `engine_path` and `verbose` go, the runtime of models that no longer run.
  - The settings, Matthias' decision of 2026-12-01. Problem **(seen)**: two setup files differ in what went. deep_flow's
    setup file is named `settings`: `setup/settings.json` takes the content of `camera.json`, without what went;
    `camera.json` and `studio.json` go. A checkout without a `.startup.json` starts on `studio` in every group
    **(seen: `SettingsStore`)**, which deep_flow's `flow` has not either, so `main.py` makes the store with
    `default_startup='settings'`. The untracked `.startup.json` on this PC is put on `settings`; on another PC it is
    changed by hand: an app whose startup file is not there starts on its defaults, only logged **(seen:
    `load_startup`)**. `trial_runs.py` (`DEFAULT_STARTUP`) follows, `oak4_probe.py` takes the default per app, as low_flow
    keeps `studio`; OAK4.md's `setup/studio.json` too.
  - `stages.py` loses `PersonDetector` and `PoseEstimator`; `tests/test_settings_files.py` stays. The tests of the groups'
    order and of the crop's interval reaching the pose pipeline move from `test_producer_type.py` to
    `test_settings_files.py`, with the groups that are left.
  - Scripts that set `pose_producer` **(seen)**: `depth_velocity_capture.py` loses the line; `cadence_probe.py` and
    `pose_recording_probe.py` measure the PC route of deep_flow and go. `oak4_probe.py` with `--app deep_flow`
    takes the camera's settings from deep_flow's new groups (`app_setup` sets the pose model, `chain_settings` takes the
    detector, its type the thresholds' class **(seen)**), and what its `PcChain` needs, the PC's detector and pose
    model, from low_flow's. `model_benchmark.py` loses the choice `--app deep_flow`: it looks in `setup.pose` and
    `setup.camera`, where deep_flow has no models **(seen)**.
  - The models, Matthias' decision of 2026-12-01: deleted, and `makemodels.bat`'s `section_deep_flow` no longer builds
    them. Problem **(seen: `main.py`)**: `apps/deep_flow/data/models` holds engines only the PC route reads,
    `rtmpose-l_384x288_fp16`, `rtmpose-m_256x192_fp16`, `yolov8n_coco_640x512` (its `R640X512`);
    and six that nothing in deep_flow reads **(deduction: no segmenter, one resolution)**: `rvm_mobilenetv3_256x192`,
    `_384x288`, `_512x384` and `_1024x768` (`_fp16`), `yolov8n_coco_480x384` and `_512x416`. They are
    files on this PC, not in git, in deep_flow's own models folder; before deleting, A2 checks that no other app
    (low_flow, hd_trio, white_space, smile) reads from `apps/deep_flow/data/models`.
  - Documents: PERCEPTION.md (*The camera's poses*, the producer table, the schedule's deep_flow alternation),
    RECORDING.md (*deep_flow records*, and the producers of `-sim`), TRACKER.md (where the flow apps' PC detector is
    said to run), `modules/flow/INPUT_THREADS.md` (`pose_producer`, `pose.enabled`), SETTINGS.md where it names
    `pose_producer` or `camera.json`, OAK4.md and CAMERA.md where they say deep_flow's poses can be the PC's, the
    README's lines that an app's install builds its TensorRT engines (deep_flow has none left; `install.bat deep_flow`
    and `makemodels.bat` skip it), the example path in `tools/models/export_yolo_onnx_to_trt.py`. The measured tables
    keep their rows; a row made by `cadence_probe.py` or `pose_recording_probe.py` says the probe is gone.

  Check: `python -m unittest discover` of `apps/deep_flow/tests`, `modules/perception/tests` and the guard tests
  (`test_stages.py` reads `stages.py`); pyright; `deep_flow` imports no `PoseEstimator`, `PersonDetector` or
  `OcSortTracker`; the settings files load with no unknown key.
- **A3. The runs.** Problem: a replay on recorded poses and A2's live wiring are only seen in the app. To do, on his go,
  with the setup file of A2: deep_flow `-sim` on the recording of A1, about 1 minute; then the same recording fed to the
  OAK4, `replay` off for the run, about 30 s. Not run by this plan: live on the OAK4 with a player, it stays owed until
  Matthias is at the studio.

  Check: a pose on every frame with a player in the replay, on every frame of a player the camera picked when fed (the
  perception monitor, `pose_pipeline` target 50 fps), no drop after the start, depth and flow as before.

The rule of PC stages: camera.md's "Prefer a PC stage for every stage a camera runs on its device, depth aside" stays as
it is (Matthias, 2026-12-01). With A2, deep_flow goes against it by decision: the camera's pose chain is its only way to
its poses.

## Rules topic A touches

- CLAUDE.md API evolution: "Prefer clean breaks over deprecation windows" (A2)
- CLAUDE.md API evolution: "Update all affected call sites in the same change" (A2)
- CLAUDE.md API evolution: "Keep settings files in sync with code changes" (A2)
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones" (A2)
- CLAUDE.md Composition and wiring: "Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from settings" (A2)
- CLAUDE.md Settings: "Prefer a description for every field and panel shown to the user" (A2)
- CLAUDE.md Project shape: "`apps/` may import `modules/`; `modules/` must never import app code" (A2)
- CLAUDE.md Types: "A commit leaves no pyright errors" (A2)
- CLAUDE.md Plans and commits: "A document describes what is built; what is not built is in the plan" (A2)
- CLAUDE.md Running code: "Run a test of the app or a GPU harness only on the user's go, and only what the plan names" (A1, A3)
- CLAUDE.md Plans and commits: "A plan step that is checked by a run or a test is one commit" (A1, A2, A3)
- camera.md: "Prefer a PC stage for every stage a camera runs on its device, depth aside" (A2)
- camera.md: "A camera's pipeline holds only the stages its settings ask for" (A2)
- panels.md: "A settings class mirrors the code it configures: a group for each step, in the order the code runs them" (A2)
- docs.md: "State each fact in one place; elsewhere, link to that section instead of restating it" (A2)
