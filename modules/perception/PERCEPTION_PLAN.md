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

## A. The perception panel follows its classes

The perception tab shows a group for each model and another for its run, and a group called `perception` that holds
only the players' boxes. **(seen)**: read in the code; **(deduction)**: inferred.

- **A1. Each model's settings hold its runner's.** Each model has a `<model>_runner` group (`ScheduledRunnerSettings`,
  `RunnerSettings` for the face detector) beside its own, which shows only `interval` and `offset` (hd_trio
  `settings.py` `PerceptionGroup`, low_flow `PcPerceptionSettings`, white_space `settings.py`, smile `cam/settings.py`)
  **(seen)**. `PersonDetectorSettings`, `PoseDetectorSettings` and `PersonSegmenterSettings` get
  `runner: Group[ScheduledRunnerSettings]`, `FaceDetectorSettings` `runner: Group[RunnerSettings]`, and each model takes
  only its settings, reading `settings.runner`. A group inside a group is the panel's usual case (hd_trio's `PoseGroup`
  features hold their filters' groups) **(seen)**. The apps' root shares runtime, folders and verbose by a dotted path
  (`runtime.as_('pose_detector.runner.runtime')`, `share` in `settings/group.py`) **(seen)**; the pose model's
  `defaults={"interval": 2}` moves with it. The settings files move each `<model>_runner` key into its model as
  `runner`, in the same change, no migration in code: hd_trio `studio.json` and `umu.json`, low_flow `settings.json` and
  `wave_test.json`, smile `Smile.json`, and the `.ui_state.json` of hd_trio and low_flow; white_space's files hold
  none **(seen)**. The models' call sites drop their runner argument: the apps, `scripts/oak4_probe.py`,
  `scripts/perception_parity.py`, smile's `online/fake.py` and `scripts/crop_faces.py`, and the perception tests. The
  readers of a runner's fields follow it into the model: low_flow `pc_perception.py` (`update` readouts) and
  `scripts/oak4_probe.py` (the interval and the models' settings it gathers) **(seen)**.
  Check: the perception and settings tests, and each app's settings files load with their values (`update_from_dict`).
- **A2. The players' boxes' prediction is its own part.** `PerceptionSettings` (`perception.py`) and its group
  `perception` name the whole stage, and hold only the prediction of the players' boxes and their lifetime, which
  `Perception._box` and `frames` read **(seen)**. A `BoxPredictor` (`box_predictor.py`) takes that code out of the
  perception stage, with `BoxPredictorSettings`: `enabled` (was `box_prediction`; the glossary's word for an on/off
  switch), `max_age` (was `detection_timeout`, seconds after the last detection a box is still cropped),
  `measurement_noise` (was `jitter`) and `process_noise` (was `level`), and `nis` as it is. `BoxKalmanFilter`'s
  `jitter` and `level` take the same two names (`utils/smoothing/box_kalman_filter.py`, its test). `Perception` takes a
  `BoxPredictor | None` in place of its settings. Its group, `box_predictor`, comes right after the tracker's in hd_trio
  and white_space (`main.py`, `settings.py`; low_flow has none), and their settings files rename the keys. It stays out
  of the tracker: the tracker steps once per detector run where the stage predicts to the capture time it crops at, and
  two host trackers (`PerCamTracker`, the panoramic one) feed it **(seen)**. `max_age` stays the predictor's: a status
  can stay TRACKED on a stale box (a camera that stops sending), and tracker-panoramic.md gives staleness to the
  consumer **(seen)**. The documents take the new names: PERCEPTION.md, UTILS.md, TRACKER.md, white_space's
  `TRACKING.md`, `LAYERS.md`, `STATES.md` and `CALIBRATION.md`, the comments in `test_panoramic_tracker.py`, and the
  docstring of `perception.py`; `STATES.md` also stops saying presence is `detection_timeout`, as the state machine
  reads the pose, which ends at `lost_timeout` (`statemachine/machine.py`) **(seen)**. Check: the perception and utils
  tests, `test_perception.py` on the predictor.
- **Check of the topic:** the perception, tracker, settings and utils tests, the guard tests, and a short `-sim` run of
  hd_trio and of white_space, each starting with its settings file's values; Matthias checks the panel. No app runs
  before; 5 s between two OAK4 runs.

Open question: `PerCamTracker`'s `stay.timeout` (and the OAK4 picker's) and the panoramic tracker's `lost_timeout` are
one concept, a lost player's lifetime, under two names **(seen)**. Should they share one name?

Rules topic A touches:
- panels.md: a panel holds the settings of its classes, a group each, in the order of its pipeline (A1, A2)
- panels.md: when a panel's groups or their order read wrong, fix the classes they come from, not the panel (A1, A2)
- CLAUDE.md Naming: name a concept by its textbook word; qualify it where two meet (A2)
- CLAUDE.md Naming: when a term changes, rename it everywhere in the same change (A2)
- glossary.md: an on/off switch is `enabled` (A2)
- CLAUDE.md Settings: prefer one settings class for a component's own settings (A1)
- CLAUDE.md API evolution: keep settings files in sync with code changes (A1, A2)
- tracker-panoramic.md: staleness is the consumer's call (A2)
- docs.md: when renaming a setting, search the documents for references to it (A2)
