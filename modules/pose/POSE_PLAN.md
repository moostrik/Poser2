# The pose package's plan

What is not built in `modules/pose`. **(seen)** marks what is read in the code, **(deduction)** what is inferred. None is built without a go. The scan of 2026-11-27 ran on the PC's files of that day: 344 pose tests pass, pyright reports 0 errors.

The order of the build, each step one commit:
1. A9's missing point once it is decided, and the check, in deep_flow and low_flow.
2. B2, A10, C2.
3. E1, E2, for what is left standing.
D1 with D2 fits anywhere. A11 to A14 come when hd_trio and white_space move. B3 comes when an app first takes an Ema node.

## A. One estimator, two readers: the analysis and the display

Today a NaN point resets every stateful step it meets: the One Euro and Ema smoothers, Chase, Lerp and the rate limiter pass the next valid value raw and restart from it (`nodes/_utils/array_euro_smooth.py:66-87`, `array_ema_smooth.py:44-50`, `array_chase.py:176`, `array_lerp.py:117`, `array_rate_limit.py:42-46`), and the `DualConfidenceFilter` on the points resets its hysteresis on a pose with no points (`dual_confidence_filters.py:55-57`) **(seen)**. Since the data pipeline hands a drop on as NaN points, each drop makes deep_flow's and hd_trio's points jump; white_space bridges it with the `StickyFiller` on the points in CLEAN, which holds with no time limit **(seen)**. SMOOTH smooths the points, derives the angles and velocities from them and smooths those again **(seen)**: double smoothing, more lag for the same noise (Matthias, 2026-11-25). In hd_trio and white_space PREDICT then fits the already smoothed, lagging window and the chase follows it; deep_flow and low_flow have no PREDICT stage, and cross with the predict interpolators, a fit on the last three smoothed frames evaluated at the tick's time (`apps/deep_flow/pose/pipeline.py`) **(seen)**. In the textbook a state estimator (Kalman) does filtering, prediction to any time and a missing measurement in one model: update on a measurement, predict only when it is missing (Matthias, 2026-11-25). A Kalman alone steps at each correction between poses, where the chase is smooth because it never jumps; the textbook combination is the estimator with a follower that blends the display toward it (dead reckoning) **(deduction)**.

The similarity and the correlation read poses on the frames; the render, the lights and the sound read them on a tick. What each needs:

| | Analysis (similarity, correlation) | Display (render, light, sound) |
|---|---|---|
| Clock    | the frames' capture times, evenly spaced | the tick's time plus the output delay   |
| Value    | the estimate at the capture time         | the estimate carried on to the show time |
| Smoothed | once, the same for every player          | may adapt: calm at rest, quick in motion |
| Lag      | allowed when equal for the players       | as low as it gets                        |
| Missing  | stays missing, so it is left out         | bridged for a short time, then gone      |
| History  | a window of seconds, with its stamps     | the last state only                      |
| Quantity | angles and angle velocities              | points, and the angles from them         |

Both are read-outs of one state per point (position, velocity, the time it holds for): the analysis reads it at the capture time, the display evaluates it at the tick. So one estimator feeds both, with two outputs and no second smoothing **(deduction)**. hd_trio's window analytics and white_space's posture similarity already read the SMOOTH stage, on the frames **(seen)**.

- A9. A point that is missing on the newest pose is NaN with score 0.0 on the tick; a point that is there is carried at most `max_horizon` past its pose and held there, never dropped for the cap **(seen)**. How long a missing point's last state is shown on the tick is not decided (it cannot be `max_horizon`: at 25 poses a second the state is already about 100 ms old). In deep_flow -sim on `20261112-125832_measure`, 0.025 % of the tick's points were NaN while there one pose earlier, and 44 % of the ticks were past the cap (2026-11-28). A sticky filler does something else: it holds the last value for as long as the joint stays hidden, which the estimator does not do. The fillers stay in the package, and deep_flow's and low_flow's two stay, both in LERP, the angle filler behind the angles derived on the tick; a pipeline drops one only where the check shows it is not needed (Matthias, 2026-11-27).
- A10. The `DualConfidenceFilter` on the points resets its hysteresis on a pose with no points **(seen)**, so a joint near the threshold flickers after each drop **(deduction)**. To do: it keeps its hysteresis through a gap shorter than `reset_gap`.
- A11. `WindowCorrelation` leaves out missing joints (built, 0e2895b0); with A5 its windows hold the once-smoothed angles and their mask.
- A12. The chase that carries the levels to the tick (the similarity in hd_trio and white_space, white_space's azimuth and distance) counts its responsiveness and friction per tick (`nodes/_utils/array_chase.py`) **(seen)**, so the same settings follow faster at a higher tick rate and have no unit **(deduction)**. To do (Matthias, 2026-11-27, the textbook form): a spring follower for arrays, the same model and name as `utils.SpringFilter` for one value **(seen)**, its damping fixed at critical, with one setting, its follow time in ms, stepped with the tick's time. It takes the chase's place for the levels when each app moves; both apps are tuned again then. Check: a unit test that the follower reaches the same value after the same time at 60 and at 120 ticks a second.
- A13. The window analytics count their window and their largest lag in frames (`window_length` 30, `max_lag` 15) **(seen)**; only hd_trio uses them **(seen)**. A frame is not a fixed time, so one settings file means another duration at another pose rate **(deduction)**. To do (Matthias, 2026-11-27), at hd_trio's rebuild: the window and the lag are set in seconds and converted to a count with the pose rate. The window holds a slot for every frame, a missing one too (`window/window_node.py`) **(seen)**, so it needs no stamp per value. hd_trio's settings file follows. Check: the pose unit tests, with one test that a window of 1 s holds 25 slots at 25 poses a second and 30 at 30.
- A14. `AngleVelocityFromPointsExtractor` gives the velocity of the geometric angle; `AngleCalibrator` scales the shoulder and slides the elbow's zero, which its defaults (scale 1, slide 0) leave out, as deep_flow and low_flow run it **(seen)**. white_space sets its own calibration, so there the calibrated angle's velocity differs **(deduction)**. To do, when white_space moves: where `AngleCalibrator` scales, its scale enters the chain-rule velocity.
- Check: deep_flow -sim on `20261124-102304_Test`, the pipeline before the estimator (up to 0d8813ad) against the one built, where `rest_speed` (0.1 to start) and `jitter` get their values, with `adaptation` `OFF`, `NIS` and `BIAS`, baseline / change / baseline, by eye for jitter, jumps and overshoot, not by an error number (Nancel 2016), and by latency, with today's pipeline as the baseline since no paper compares an estimator with One Euro on poses, and the angle velocity and the motion at rest read from the SMOOTH window against today's; Matthias decides. Before it, one recording of a still player at a few distances gives `r` and shows whether the jitter grows with the box. The settings files of deep_flow and low_flow follow in the same commits. It is also the check of what Matthias saw: with poses on every other frame the interpolation looked less smooth than before in deep_flow -sim on `20261124-102304_Test`, and live not very smooth, the points sitting well **(site fact, 2026-11-24)**; never tested with the one-frame skip. So check live too. low_flow moves in the same commits and gets one start.

The order (Matthias, 2026-11-27): deep_flow and low_flow move first; hd_trio at its rebuild; white_space after the check. The predictors, the PREDICT stage and the chase interpolators stay until the last app has moved. B2 touches the smoothers, predictors and interpolators; it is built after A1 to A9, on the nodes as they are then. The predictors, with their fixed `lead` of 1/30 s past the frame's stamp (`nodes/filters/predictors.py`), leave with the last app's PREDICT stage **(seen)**.

Deductions to measure in the check, not to build:
- Poses on every other frame: the display then runs 40 ms and more ahead of the newest pose, and the error of any extrapolation grows with the acceleration times the horizon squared. No estimator removes that; the `horizon` readout shows the distance.
- An adapting filter lags a slow player more than a fast one. Its error in value stays bounded, so the correlation should barely move; compare the correlation on the CLEAN and the SMOOTH window of one recording.

Sources: the research of 2026-11-27, [POSE_ESTIMATOR_RESEARCH.md](POSE_ESTIMATOR_RESEARCH.md), with every paper linked: Bar-Shalom, Li, Kirubarajan, "Estimation with Applications to Tracking and Navigation" (the adaptive rule); Casiez, Roussel, Vogel, "1€ Filter", CHI 2012; LaViola 2002 and 2003 (predictive tracking); Nancel et al., UIST 2016 and 2018 (what prediction looks like); Murphy, "Believable Dead Reckoning for Networked Games", 2011; Malaguti et al. 2019 (noise from the score); Gu et al. (score calibration); MediaPipe's landmark smoothing code (scaling by the box).

## B. The nodes and the pipeline's steps

- B2. Six nodes never stop following their settings: they unbind only in `__del__`, which never runs, because the settings' callback lists (`utils.Broadcast`) hold the bound methods and so keep the node alive (seen for `ArtNetBars` in the inout scan; for these six a **(deduction)** from the same mechanism): `nodes/filters/ema_smoothers.py`, `euro_smoothers.py`, `moving_average_smoothers.py`, `predictors.py`, `rate_limiters.py` and `nodes/interpolators/base_interpolator.py`. They bind only to copy fields into their array filter **(seen)**. To do (Matthias, 2026-11-27): each node reads its settings when it processes a pose and passes the values to its filter; the bind and `__del__` go, and no close is needed. Check: the pose unit tests.
- B3. The Ema smoother node (`nodes/filters/ema_smoothers.py`) hands one `EmaSmootherSettings` pair, attack 0.95 and release 0.8 by default, to every feature it smooths **(seen)**. For a joint angle, a point or a box that pair is only a direction: a turn or a move one way follows faster than the other way, and with left and right angles mirrored (`angle_utils.py`, `_SIGN`) the left and right elbow would follow at different speeds **(deduction**, not measured**)**. To do (Matthias, 2026-11-27, the textbook form): two smoothers, each named for what it is. The Ema smoother is plain exponential smoothing with one rate, for angles, points and boxes. The envelope follower has attack and release, for the levels (angle velocity, motion, symmetry, similarity), where rise and fall mean something. The array filter stays one: the Ema is the follower with attack equal to release. No app uses these nodes and no settings file holds an `EmaSmootherSettings` **(seen)**, so no app or settings file changes, and nobody notices today: it is built when an app first takes an Ema node. Check: the pose unit tests, with one new test that a positive and a negative step follow alike in the Ema.

The array filters in `nodes/_utils` stay in pose, so pose can stand on its own; utils keeps its own single-value
filters for the other packages (his word 2026-11-22).

## C. The analysis

- C2. The same code twice: `_JointAggregator` in `window_similarity.py` and `window_correlation.py`; the thread, `submit` and callback list of `WindowSimilarity` and `WindowCorrelation`, both plain lists where the rule asks a `utils.Broadcast`, both logging an exception without its traceback; `_create_predicted_data` (`filters/predictors.py`) and `_create_interpolated_data` (`interpolators/base_interpolator.py`) **(seen)**. To do: with A, since A decides what the correlation reads and which of these classes stay.

## D. The recorder

- D1. Two classes are named `Recorder`, the pose package's and `modules/recording`'s, so hd_trio needs three aliases to tell them apart and white_space one **(seen)**. To do: the package's `Recorder` (HDF5 per stage, `recorder/recorder.py`) becomes `PoseRecorder`, and its `RecorderSettings` becomes `PoseRecorderSettings`; `recorder/recorder.py` becomes `recorder/pose_recorder.py`. `recorder/__init__.py`, the package's `__init__.py` and `tests/test_frame_io.py` follow **(seen)**. hd_trio's `main.py` drops its aliases `Recorder as PoseRecorder`, `RecorderSettings as PoseRecorderSettings` and `Recorder as VideoRecorder` for `modules/recording`'s `Recorder`, and white_space's `main.py` drops `Recorder as VideoRecorder` **(seen)**. hd_trio's `settings.py` drops its alias too; its subclass `_PoseRecorderSettings` then differs from its base by an underscore only and takes a name of its own **(seen)**. The log text already says `PoseRecorder` **(seen)**. Why: "Similar things share the noun and differ by a qualifier"; the user chose this on 2026-11-22. Tests: the pose tests, the recording tests, pyright.
- D2. The pose `Recorder` binds four settings callbacks and never unbinds them; it has no stop (`recorder/recorder.py`) **(seen)**. A recorder built a second time on the same settings would start and stop twice **(deduction)**; no app does so today. To do, in passing with D1 and not as a build of its own: an explicit `stop` that unbinds, called from the app's stop.

## E. Panel text and the document

- E1. 33 of the package's 116 settings fields have no description, so their sliders have no panel text: the chase's `responsiveness` and `friction`, the Ema `attack` and `release`, the dual confidence thresholds, the sticky fillers, the window size **(seen)**. To do: after A, for the fields that stay.
- E2. The package has no document. The reasons sit in docstrings: the chase's tuning table, the One Euro tuning order, why the window is built on demand; `frame/frame.py`'s authoring guide names a `FilterTracker` in `main.py` that is gone, `WindowSimilarity`'s docstring a `FrameSimilarity` and DTW that do not exist **(seen)**. To do: `POSE.md` after A (the stages, the nodes, the missing-value contract, the similarity, and the reasons from `POSE_ESTIMATOR_RESEARCH.md` that hold the design; the research file stays as their source), the docstrings cut to what the thing is. Rule: `CLAUDE.md` Docstrings, `docs.md`.

## F. Small findings

Nothing shows in use, so none is a build of its own: each is fixed in passing when its file is touched anyway (Matthias, 2026-11-27).

- F2. Names: `ANGLE_MOTION_NORMALISATION` and "normalised" for the American spelling (7), "person" for "player" in docstrings (8) **(seen)**. Rule: `glossary.md`.
- F3. `nodes/_utils/array_moving_average.py` says "ring buffer" in place of "circular buffer" (its docstring and two comments). Why: the buffer is one, written at `_buffer_index = (_buffer_index + 1) % _window_size`, and "ring buffer" is the repo's one term for it (`LogRingBuffer`, `WindowNode`) **(seen)**. Check: the pose unit tests.

## Open questions

- Each keypoint's uncertainty for the One Euro filter (noted 2026-11-18): RTMPose gives per keypoint a distribution over its SimCC bins, a narrow peak where the model is sure and a wide or double one where it is not; today only the peak's height reaches the pipeline, as the score (`modules/inference/pose/decode.py`). The distribution's width could set how strongly the One Euro filter smooths each point: harder where the model is unsure, lighter where it is sure. Cheap to compute next to the decode **(deduction)**; no paper tests it for human pose (the pose model's research, 2026-11-18, [INFERENCE.md](../inference/INFERENCE.md#the-models-and-their-files)). Built, it would be the width carried as a feature beside the score and the filter's cutoff scaled by it; whether it steadies the points more than the filter's own settings is to be measured
- Feedback on a change made from the inference package (2026-11-20): `has_points` moved beside `Frame` in `frame/frame.py` (fd65fde4), with `modules/recording` now importing `modules.pose` for its pose packing
- What the steps cost per frame (scan 2026-11-27, from the Rules thread): a stage runs one node object per player per step, each making a new `Frame` (`trackers/filter_pipeline.py`), about 20 steps a pose in deep_flow and about 45 in white_space, and `WindowTracker.process` writes 18 features times the players under a lock in every stage with a window **(seen)**. Each is small; together they hold the GIL every frame **(deduction)**. Before any fix: the cost of one step and of one window write per frame, from the stages' `Pose <stage>` timers in a run of each app. If the new `Frame` per step is the cost, `pose-data.md` "produce enriched output frames instead" is a rule finding.
- `WindowCorrelation`'s leader score for a pair with no joint read is 0.5 with score 1.0, where `WindowSimilarity` gives 0 with score 0 (found building the correlation's fix, 2026-11-28). Should an unread pair's leader score be NaN with score 0.0 too?

## The rules it touches

- `CLAUDE.md` Composition and wiring, fix a problem where it is made, not where it shows: A
- `CLAUDE.md` Data pipeline, a stage treats a missing value the same whatever its cause: A9
- `CLAUDE.md` Settings, read a field when it is used: B2
- `CLAUDE.md` Settings, a setting follows the quantity it controls, in a form that is easy to set: A12, A13
- `CLAUDE.md` Naming, one term everywhere it appears: A12, F2, F3
- `CLAUDE.md` Composition, a value derived from pose data is the pipeline's, and so are its settings: the SimCC width, and how much the filter follows it
- `CLAUDE.md` Settings, components that bind() must unbind() the same callbacks on teardown: B2, D2
- `CLAUDE.md` Composition and wiring, clean up in an explicit stop or teardown, never in `__del__`: B2
- `CLAUDE.md` Packages, code that does the same is written once: C2
- `CLAUDE.md` Naming, similar things share the noun and differ by a qualifier: D1
- `glossary.md`, a settings class is `<ClassName>Settings`, after the class it configures: D1
- `CLAUDE.md` Settings, prefer a description for every field and panel shown to the user: E1
- `CLAUDE.md` Docstrings, reasons sit in the package's document: E2
- `docs.md`, a document is short and states what is built: `POSE_ESTIMATOR_RESEARCH.md` is a source, not a document; where sources live is for the Rules thread
