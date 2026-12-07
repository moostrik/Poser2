# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## A. Perception's health

Perception has no verdict of its own. Each app shows what its own code measures **(seen)**:
- hd_trio, low_flow and deep_flow: the join's `avg_fps` and `latency` as plain numbers (`PerceptionFrameJoinSettings`).
- low_flow and deep_flow: a `StreamSettings` with health, fps and latency for players, poses and (low_flow) masks,
  written by their own `StreamMeter`s:
  - low_flow: `apps/low_flow/camera_perception.py` and `pc_perception.py`;
  - deep_flow: `apps/deep_flow/camera_perception.py`.
- white_space and smile: nothing.
A model that falls behind its images is seen only in the log or the timing report. The cameras have one pinned light
(`CameraHealth`) and the drops have one (`modules/panel/server.py`, `drops`); perception is the stage between them.
Topic A is built after topic B.

1. **The stream meter's words.**
   - `StreamMeter`, `StreamSettings` and `update_readout` stay in the camera contract: `modules/utils` cannot hold
     `StreamSettings`, because `modules/settings` imports utils, and five camera backends' settings extend it
     **(seen)**. Perception imports them from `modules.camera`, as low_flow and deep_flow already do.
   - Today two texts speak of a camera only **(seen)**:
     - the docstrings of `stream_meter.py` and `StreamSettings`, "a stream of a camera";
     - `StreamSettings.latency`'s description, "Capture to arrival on the PC".
     A perception stream's latency is capture to its result.
   - Reword both so they hold for any stream: a stream measured against a requested rate; latency, capture to the
     stream's item, average (ms).
   - Check: the camera tests.
2. **Each producer meters its own stream.**
   - Today the meters sit in app code, and only on low_flow and deep_flow **(seen)**. The expected rate of a stream is
     known only to what makes it.
   - Each producer holds a `StreamMeter` per camera and a `StreamSettings` group of its own in its settings, so the
     panel follows the classes. It writes the worst camera's readout (`update_readout`) on the app's tick, against
     its expected rate:
     - **The person detector's `detections`** (`PersonDetectorSettings`): against the camera's rate ÷ its
       `runner.interval`, counted where it ran. Every model checks its own rate; the player selector, which runs no
       model, gets no meter.
     - **The pose model's `poses`** (`PoseDetectorSettings`): against the camera's rate ÷ its `runner.interval`, read
       at each update. It counts a set it ran, not one it skipped.
     - **The segmenter's `masks`** (`PersonSegmenterSettings`): the same, gray while it is off.
     - **The face detector's `faces`** (`FaceDetectorSettings`): against the rate of the images handed to it, gray
       while none come. smile hands it images only while the camera states run (apps/smile/main.py `_judge_image`)
       **(seen)**.
     - **The join's `perception_frames`**: `PerceptionFrameJoinSettings` becomes a `StreamSettings`. Its `avg_fps`
       becomes `fps`, judged against the camera's rate, from a meter per camera in place of its `FPS` and `Latency`.
     - **`CameraPerception` on the camera route** (low_flow, deep_flow): its `players`, `poses` and `masks` meters
       stay, against the camera's rate. The camera runs every model on every image **(seen)**.
   - A producer adds to its meter where it ran, never in its drop path: a dropped item goes on as an empty result
     (`PersonDetector.drop`, `PoseDetector.drop`, `FaceDetector.drop`) **(seen)**, and counted there it would hide a
     model that falls behind. A pose set with no players counts as a run.
   - A model takes the camera's rate by constructor and is gray without one. The scripts that build the models pass
     none: `scripts/model_benchmark.py`, `scripts/perception_parity.py`, `scripts/oak4_probe.py`, and smile's
     `online/fake.py` and `scripts/crop_faces.py`.
   - Which producers each app has:
     - hd_trio and low_flow PC: person detector, pose model, segmenter, join;
     - low_flow CAMERA and deep_flow: `CameraPerception`, join;
     - smile: face detector;
     - white_space: pose model, which takes the camera's rate by constructor (apps/white_space/main.py).
   - `PcPerception`'s own meters and its `players`/`poses`/`masks` groups go: its models meter themselves.
   - Settings files:
     - `apps/low_flow/data/settings/setup/settings.json` and `wave_test.json`;
     - `apps/deep_flow/data/settings/setup/settings.json`;
     - `apps/hd_trio/data/settings/setup/studio.json` and `umu.json`;
     - `apps/white_space/data/settings/setup/public.json` and `studio.json`, the pose model's `poses` group;
     - smile Smile.json;
     - the `.ui_state.json` keys of the moved groups.
   - Docs:
     - PERCEPTION.md, a section *Perception's health* with each stream and its expected rate;
     - LOW_FLOW.md and DEEP_FLOW.md.
   - Check:
     - the perception tests, with a test per producer of its rate against its interval (gray masks while off, gray
       faces without images);
     - `apps/low_flow/tests/test_perception_settings.py`, which lists the PC group's children;
     - `apps/deep_flow/tests/test_settings_files.py`, the five apps' tests, every app's settings files loading with no
       unknown key, and pyright.
3. **One perception light, pinned, on the camera light's logic.**
   - Today a perception stream that falls behind shows nowhere on the main panel **(seen)**. `CameraHealth` holds the
     logic such a light needs, for the cameras only (modules/camera/camera_health.py).
   - `HealthLight` (`modules/utils/health_light.py`) is that logic, over a Protocol, `HealthPart`: a `name`, a
     `health` (`Verdict`) and a `reason`. On each update it gives:
     - the worst part's verdict, gray counted as green;
     - gray for `START_TIME` after its first update;
     - one log line as a part turns worse;
     - the reasons of the parts that are off.
     It holds no settings: each light writes its own. It serves the rig level only: `CameraHealth` over the cameras,
     `PerceptionHealth` over the producers.
   - A camera's own light, the worst of its parts (`CameraParts`, modules/camera/camera_status.py), stays as it is,
     and so does `CameraPart`.
   - `CameraStatus` stays as it is: other code reads its parts' verdicts, its video's rate and its mount deviation
     **(seen)**. It gets the `HealthPart` shape: a `name` (the camera's), and its `verdict` is renamed `health`
     everywhere, one word with `StreamMeter` and the panel field. The readers: `camera_health.py`, and the tests
     `oak4/tests/test_retry.py`, `camera/tests/test_camera_status.py` and `webcam/tests/test_camera.py`.
     `CameraHealth` keeps `CameraHealthSettings` and its label "camera", and takes its verdict from `HealthLight`,
     with each camera's status as a part. This touches the camera's code: the Video and Camera thread is told before
     the build. Its tests: `modules/camera/tests/test_camera_health.py` and `test_camera_status.py`.
   - `PerceptionHealth` (`perception_health.py`) takes the producers' meters as its parts, each handing its verdict
     from the object, never from its `Field.DISPLAY` value. A `StreamMeter` has `name`, `health` and `reason`
     already **(seen)**; the join hands its meters as the others do. Its settings, `PerceptionHealthSettings`, hold `reason` and
     `health`, labeled "perception", and are pinned in every app; in white_space it holds its pose model. In smile,
     which has no camera light, it stands beside "drops". It is updated on the render tick, as the camera light is.
   - Drops are not counted here: every perception stage already adds its drops to the one tally behind the "drops"
     light, which names the stages that dropped. A second count would be a parallel system **(deduction)**.
   - Docs: UTILS.md, `HealthLight`; CAMERA.md, *The cameras' health*, links to it; PERCEPTION.md,
     *Perception's health*.
   - Check: a `test_health_light` in utils (worst verdict, gray at start, one log line as a part turns worse), the
     camera tests, a `test_perception_health`, the apps' tests and pyright. Matthias judges the panel himself.

## B. Players chosen by a selector

`PerCamTracker` (`modules/tracker/per_cam_tracker.py`) tracks nothing: OC-SORT makes the tracklets, and it chooses the
players from them. It holds `max_players` slots per camera, fills a free slot through the enter gates, keeps a
player through the stay gates and ends one at `stay.timeout` **(seen)**. The OAK4 does the same in its crop Script,
with a copy of the same functions called "the picker" (`oak4/stages/player_picker.py`, `pose_crop.py`) **(seen)**.
So there are two names for one job, and the class sits in `modules/tracker`, away from the crop step it feeds. The
textbook word is target selection. white_space and its `PanoramicTracker` stay out of this topic; their refactor waits.

1. **`PerCamTracker` becomes `PlayerSelector`, in perception.**
   - Moves:
     - `modules/tracker/per_cam_tracker.py` to `modules/perception/player_selector.py`, with `PerCamTracker` renamed
       `PlayerSelector` and `PerCamTrackerSettings` renamed `PlayerSelectorSettings`;
     - `modules/tracker/player_picker.py` to `modules/perception/player_selection.py`: "picker" becomes "selector" in
       its words, and `pick_players` becomes `select_players`;
     - `player_gates` and `PlayerGates` keep their names;
     - the names its `Stage`, `Broadcast`s and timer carry, `'PerCamTracker'`, become `'PlayerSelector'`, and so
       does the test that checks the thread's name.
   - The camera's copy (`oak4/stages/player_picker.py`) becomes `player_selection.py` with `select_players` in the
     same step: `tests/test_parity.py` compares the two copies' sources by their paths (`PICKER_COPIES`, which
     becomes `SELECTOR_COPIES`), so the two copies rename together **(seen)**. Its test,
     `oak4/tests/test_player_picker.py`, imports the file by path and becomes `test_player_selection.py` with it;
     `pose_crop.py` imports it and embeds `select_players` in its Script.
   - The selector takes `LOST_TIME`, the default and maximum of `stay.timeout`, from `modules.tracker` (OC-SORT's
     lifespan), as it does today. The direction is clean: the tracker never imports perception **(seen)**.
   - The import sites that follow:
     - hd_trio: `main.py`, `settings.py`, `render/hd_trio_render.py`;
     - low_flow: `pc_perception.py`, `camera_perception.py`, `perception_route.py`, `settings.py`,
       `render/low_flow_render.py`;
     - deep_flow: `camera_perception.py`, `render/deep_flow_render.py`;
     - render: `modules/render/modules/tracker/player_areas_draw.py` and its test,
       `modules/render/shared/perception_monitor_layer.py`;
     - scripts: `scripts/oak4_probe.py`, `scripts/perception_parity.py`;
     - `tests/test_parity.py`;
     - `modules/tracker/__init__.py`, which drops these names, and `modules/perception/__init__.py`, which adds them.
     The render already imports perception **(seen: `perception_depth_layer.py`)**.
   - The panel groups: hd_trio `setup.perception.tracker` and low_flow `perception.pc.tracker` become
     `player_selector`, with the panel text "The PC's player selector".
   - Settings files:
     - `apps/hd_trio/data/settings/setup/studio.json` and `umu.json`;
     - `apps/low_flow/data/settings/setup/settings.json` and `wave_test.json`;
     - the `.ui_state.json` of hd_trio and low_flow.
   - The test `modules/tracker/tests/test_per_cam_tracker.py` moves to
     `modules/perception/tests/test_player_selector.py`, still driving `_add_tracklet` and `_update_and_notify`
     (step 3 gives perception.md that line).
   - Docs and docstrings:
     - TRACKER.md: its per-camera tracker section moves to PERCEPTION.md, and its intro and table name the selector;
     - TRACKER_PLAN.md: its two questions that name the picker;
     - PERCEPTION.md (lines 65–68, 118, 121, 365), TIMING.md, HD_TRIO.md, LOW_FLOW.md;
     - `modules/render/modules/tracker/__init__.py` ("the per-camera tracker's areas"), and the three apps' render
       docstrings ("the picker's" gates).
   - Check:
     - the perception, tracker and render tests;
     - `tests/test_parity.py`, the guard tests and the oak4 tests in `.venv`;
     - hd_trio's and low_flow's tests, `apps/low_flow/tests/test_perception_settings.py` included;
     - every app's settings files loading with no unknown key, and pyright.
2. **The camera's copy speaks the same words.**
   - The camera may not import perception **(seen: `tests/test_layering.py`)**, so its copy stays a copy.
   - Renames:
     - `picker_gates` becomes `selector_gates`, at its uses: `pose_crop.py`, the `oak4` and `stages` `__init__.py`,
       and low_flow's and deep_flow's `camera_perception.py`;
     - the docstrings of `pose_crop.py` and the Script's comments.
   - `CameraEnterSettings`, `CameraStaySettings` and `CameraPoseCropSettings` hold no picker word and keep their names.
   - OAK4.md, at lines 185, 193 and 244, says "selector".
   - Check: `tests/test_parity.py` and the oak4 tests in `.venv`.
3. **The rule lines.** This step edits `.claude/rules/glossary.md` and `.claude/rules/perception.md`, so a go for it
   names them.
   - glossary.md, "Settings groups shared by the apps: … `tracker`": white_space keeps `tracker` (its
     `PanoramicTrackerSettings`); hd_trio and low_flow move to `player_selector`. The line names both.
   - The glossary gains: the stage that chooses players from tracklets is the "player selector" (`PlayerSelector`),
     not `PerCamTracker` or "picker".
   - `.claude/rules/tracking.md`'s line "Drive tracker tests synchronously through `_add_tracklet` /
     `_update_and_notify`" stays there for the panoramic tracker. `.claude/rules/perception.md`, whose paths
     (`modules/perception/**`) cover the moved test, gains the same line for the selector's tests.
   - Check: the guard tests (the glossary test).

## Owed

- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `device` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).
- LowMeasure holds PC poses, unstraightened, and is to be re-recorded through the OAK4; until then the CAMERA runs feed
  it to the camera.

Open question: should a reader of finished images hear a dropped image as missing? Today neither a queue drop nor a
failed upload wait reaches it **(seen)**.

Open question: the player selector's `stay.timeout` (on the PC and the camera) and the panoramic tracker's
`lost_timeout` are one concept, a lost player's lifetime, under two names **(seen)**. Should they share one name?

## Rules topic A touches

- A stage that drops an item shows the count to the user: the drops stay in the one "drops" light
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it
- Fix a problem where it is made, not where it shows: each producer meters its own stream
- A panel holds the settings of its classes, a group each: each stream's readout sits in its producer's group
- Prefer a shared class that holds only what all its users have: `HealthLight` holds only the logic both lights use
- Remove obsolete pathways instead of leaving parallel legacy ones: `PcPerception`'s meters and the join's `FPS` go
- `modules/camera/` is the camera contract: perception imports the stream meter from it
- The pose frame is `Frame`; every other frame type is qualified: the stream is `perception_frames`
- Use no synonyms for one concept: `CameraStatus.verdict` becomes `health`
- Keep `Field` descriptions to one short line of panel text: what the value is and its unit

## Rules topic B touches

- Name a concept by its textbook word, and use that one word everywhere: target selection, the "player selector"
- Use no synonyms for one concept across modules: "picker" and `PerCamTracker` become "selector"
- When a term changes, rename it everywhere in the same change: code, panel, settings files, docs, rules
- A package is one thing, and its name is that thing: `modules/tracker` keeps only trackers
- A camera is agnostic of the stages before and after it: the camera's selector stays a copy
- Only the stage that chooses the players ends a player: the selector ends players on the PC route
- Drive tracker tests synchronously through `_add_tracklet` / `_update_and_notify`: also in perception.md
- Keep settings files in sync with code changes: the `player_selector` groups
