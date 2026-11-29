# The pose package's plan

What is not built in `modules/pose`; what is built is in [POSE.md](POSE.md). **(seen)** marks what is read in the code, **(deduction)** what is inferred. None is built without a go. The scan of 2026-11-27 ran on the PC's files of that day: 437 pose tests pass at the last build, pyright reports 0 errors.

The order of the build, each step one commit:
1. The check, in deep_flow and low_flow.
A12, A14, A15 and A16 come when hd_trio and white_space move. B3 comes when an app first takes an Ema node.

## A. One estimator, two readers: the analysis and the display

Today a NaN point resets every stateful step it meets: the One Euro and Ema smoothers, Chase, Lerp and the rate limiter pass the next valid value raw and restart from it (`nodes/_utils/array_euro_smooth.py:66-87`, `array_ema_smooth.py:44-50`, `array_chase.py:176`, `array_lerp.py:117`, `array_rate_limit.py:42-46`), and the `DualConfidenceFilter` on the points resets its hysteresis on a pose with no points (`dual_confidence_filters.py:55-57`) **(seen)**. Since the data pipeline hands a drop on as NaN points, each drop makes deep_flow's and hd_trio's points jump; white_space bridges it with the `StickyFiller` on the points in CLEAN, which holds with no time limit **(seen)**. SMOOTH smooths the points, derives the angles and velocities from them and smooths those again **(seen)**: double smoothing, more lag for the same noise (Matthias, 2026-11-25). In hd_trio and white_space PREDICT then fits the already smoothed, lagging window and the chase follows it; deep_flow and low_flow run the estimator and cross by dead reckoning (`apps/deep_flow/pose/pipeline.py`) **(seen)**; the rest of this paragraph is hd_trio's and white_space's state. In the textbook a state estimator (Kalman) does filtering, prediction to any time and a missing measurement in one model: update on a measurement, predict only when it is missing (Matthias, 2026-11-25). A Kalman alone steps at each correction between poses, where the chase is smooth because it never jumps; the textbook combination is the estimator with a follower that blends the display toward it (dead reckoning) **(deduction)**.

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

The system the remaining steps complete (Matthias, 2026-11-28, "sounds right"): one estimator for each thing that moves, each joint and the box, keeping its position, its speed and how unsure it is. It measures (a pose corrects it, the detector's confidence is the measurement's weight, an impossible measurement is refused), it predicts (position plus speed times time, more unsure the longer since a measurement), and it answers whoever asks, for the moment they ask: the position, a score that is its own certainty, and nothing once it is too unsure. The analysis asks at each pose's time, the display at each tick's time. How a fading joint looks, or holding a last value, is the reader's. Built: measuring with the confidence as weight, predicting the joints to the tick, the score and losing a joint that is too unsure, the box estimated once in inference with its noise in box sizes. Not built: refusing an impossible measurement, which is an open question.

- A12. The chase that carries the levels to the tick (the similarity in hd_trio and white_space, white_space's azimuth and distance) counts its responsiveness and friction per tick (`nodes/_utils/array_chase.py`) **(seen)**, so the same settings follow faster at a higher tick rate and have no unit **(deduction)**. The spring follower is built (`SpringFollower`, `follow_time` in ms). To do, when each app moves: it takes the chase's place for the levels, as a step on the tick or as an interpolator of its own where a level crosses from the frames; both apps are tuned again then.
- A14. `WindowCorrelation` leaves out missing joints (built, 0e2895b0); its windows hold the once-smoothed angles and their mask where an app runs the estimator.
- A15. The window analytics count their window and their largest lag in frames (`window_length` 30, `max_lag` 15) **(seen)**; only hd_trio uses them **(seen)**. A frame is not a fixed time, so one settings file means another duration at another pose rate **(deduction)**. To do (Matthias, 2026-11-27), at hd_trio's rebuild: the window and the lag are set in seconds and converted to a count with the pose rate. The window holds a slot for every frame, a missing one too (`window/window_node.py`) **(seen)**, so it needs no stamp per value. hd_trio's settings file follows. Check: the pose unit tests, with one test that a window of 1 s holds 25 slots at 25 poses a second and 30 at 30.
- A16. `AngleVelocityFromPointsExtractor` gives the velocity of the geometric angle; `AngleCalibrator` scales the shoulder and slides the elbow's zero, which its defaults (scale 1, slide 0) leave out, as deep_flow and low_flow run it **(seen)**. white_space sets its own calibration, so there the calibrated angle's velocity differs **(deduction)**. To do, when white_space moves: where `AngleCalibrator` scales, its scale enters the chain-rule velocity.
- Check: deep_flow -sim on `20261124-102304_Test_v2`, the pipeline before the estimator (up to 0d8813ad) against the one built, where `rest_speed` (0.1 to start), `jitter` and `max_deviation` (0.05 to start; by eye the lines and the fluid's input, which shift with the score) get their values, the tick without the sticky fillers and with the motion level eased by the follower (`pose.motion.follower`, 380 ms to start, the lag of the moving average it replaced) by eye in the stage drawings (if the result is good, deep_flow keeps it and hd_trio follows, Matthias, 2026-11-28), `max_horizon` 0.065 against 0.1 by eye (at 0.065 the cap acted on 44 % of deep_flow's ticks, a stutter at the pose rate by **deduction**, not seen on screen), with `adaptation` `OFF`, `NIS` and `BIAS`, baseline / change / baseline, by eye for jitter, jumps and overshoot, not by an error number (Nancel 2016), and by latency, with today's pipeline as the baseline since no paper compares an estimator with One Euro on poses, and the angle velocity and the motion at rest read from the SMOOTH window against today's; Matthias decides. Before it, one recording of a still player at a few distances gives `r` and shows whether the jitter grows with the box. The settings files of deep_flow and low_flow follow in the same commits. It is also the check of what Matthias saw: with poses on every other frame the interpolation looked less smooth than before in deep_flow -sim on `20261124-102304_Test_v2`, and live not very smooth, the points sitting well **(site fact, 2026-11-24)**; never tested with the one-frame skip. So check live too. low_flow moves in the same commits and gets one start.

The order (Matthias, 2026-11-27): deep_flow and low_flow move first; hd_trio at its rebuild; white_space after the check. The predictors, the PREDICT stage and the chase interpolators stay until the last app has moved. The predictors, with their fixed `lead` of 1/30 s past the frame's stamp (`nodes/filters/predictors.py`), leave with the last app's PREDICT stage **(seen)**.

Deductions to measure in the check, not to build:
- Poses on every other frame: the display then runs 40 ms and more ahead of the newest pose, and the error of any extrapolation grows with the acceleration times the horizon squared. No estimator removes that; the `horizon` readout shows the distance.
- An adapting filter lags a slow player more than a fast one. Its error in value stays bounded, so the correlation should barely move; compare the correlation on the CLEAN and the SMOOTH window of one recording.

Sources: the research of 2026-11-27, [POSE_ESTIMATOR_RESEARCH.md](POSE_ESTIMATOR_RESEARCH.md), with every paper linked: Bar-Shalom, Li, Kirubarajan, "Estimation with Applications to Tracking and Navigation" (the adaptive rule); Casiez, Roussel, Vogel, "1€ Filter", CHI 2012; LaViola 2002 and 2003 (predictive tracking); Nancel et al., UIST 2016 and 2018 (what prediction looks like); Murphy, "Believable Dead Reckoning for Networked Games", 2011; Malaguti et al. 2019 (noise from the score); Gu et al. (score calibration); MediaPipe's landmark smoothing code (scaling by the box).

## B. The nodes and the pipeline's steps

- B3. The Ema smoother node (`nodes/filters/ema_smoothers.py`) hands one `EmaSmootherSettings` pair, attack 0.95 and release 0.8 by default, to every feature it smooths **(seen)**. For a joint angle, a point or a box that pair is only a direction: a turn or a move one way follows faster than the other way, and with left and right angles mirrored (`angle_utils.py`, `_SIGN`) the left and right elbow would follow at different speeds **(deduction**, not measured**)**. To do (Matthias, 2026-11-27, the textbook form): two smoothers, each named for what it is. The Ema smoother is plain exponential smoothing with one rate, for angles, points and boxes. The envelope follower has attack and release, for the levels (angle velocity, motion, symmetry, similarity), where rise and fall mean something. The array filter stays one: the Ema is the follower with attack equal to release. No app uses these nodes and no settings file holds an `EmaSmootherSettings` **(seen)**, so no app or settings file changes, and nobody notices today: it is built when an app first takes an Ema node. Check: the pose unit tests, with one new test that a positive and a negative step follow alike in the Ema.

The array filters in `nodes/_utils` stay in pose, so pose can stand on its own; utils keeps its own single-value
filters for the other packages (his word 2026-11-22).

## C. The analysis

Notes for when the similarity is worked on (Matthias, 2026-11-28), no steps yet:
- What is built leaves these open: the estimator keeps a missing joint's predicted state and its uncertainty inside until it is lost, so handing them on at the frames is an output choice, and a smoother would run on the same states.
- The analysis reads the estimate on the frames, where a missing joint is NaN with score 0.0 and nothing is predicted (Matthias, 2026-11-28). The textbook would hand on the predicted value with its uncertainty; whether a short gap should be filled for the similarity is open.
- A reader that can wait a few poses can have a better estimate than a filter gives: a fixed-lag smoother (textbook). The similarity and the correlation could afford that delay; whether they gain from it is not measured.
- An angle's score is the lowest of its three points' scores **(seen)**. An angle from a limb that is short in the picture swings with the smallest wobble of a point, however sure the points are; the textbook carries the points' uncertainty through to the angle, so its score falls with the limb's length in the image. The angles follow from the estimated points and get no estimator of their own (Matthias asked, 2026-11-28: estimate where you measure, no second smoothing, the angles match the joints drawn).
- The scores the analysis reads in SMOOTH are the estimator's, presence times certainty, not the detector's confidence; the similarity's and the correlation's use of the scores is to be read again then.


## D. The recorder


## E. Panel text and the document


## F. Small findings

Nothing shows in use, so none is a build of its own: each is fixed in passing when its file is touched anyway (Matthias, 2026-11-27).

- F2. Names: `ANGLE_MOTION_NORMALISATION` and "normalised" for the American spelling (7), "person" for "player" in docstrings (6) **(seen)**. Rule: `glossary.md`.
- F3. `nodes/_utils/array_moving_average.py` says "ring buffer" in place of "circular buffer" (its docstring and two comments). Why: the buffer is one, written at `_buffer_index = (_buffer_index + 1) % _window_size`, and "ring buffer" is the repo's one term for it (`LogRingBuffer`, `WindowNode`) **(seen)**. Check: the pose unit tests.
- F4. `TemporalStabilizer.process` loops in Python over every element on every frame, and its `max_gap_frames` and `min_consecutive_frames` count frames where the confidence filter's `reset_gap` is seconds (found by the Rules thread reading `temporal_stabilizers.py`, 2026-11-28; which app uses it is not checked). Rule: `pose-data.md`, no Python loops over numeric arrays in code that runs every frame; the same problem as A15.

## Open questions

- Each keypoint's uncertainty for the One Euro filter (noted 2026-11-18): RTMPose gives per keypoint a distribution over its SimCC bins, a narrow peak where the model is sure and a wide or double one where it is not; today only the peak's height reaches the pipeline, as the score (`modules/inference/pose/decode.py`). The distribution's width could set how strongly the One Euro filter smooths each point: harder where the model is unsure, lighter where it is sure. Cheap to compute next to the decode **(deduction)**; no paper tests it for human pose (the pose model's research, 2026-11-18, [INFERENCE.md](../inference/INFERENCE.md#the-models-and-their-files)). Built, it would be the width carried as a feature beside the score and the filter's cutoff scaled by it; whether it steadies the points more than the filter's own settings is to be measured
- Feedback on a change made from the inference package (2026-11-20): `has_points` moved beside `Frame` in `frame/frame.py` (fd65fde4), with `modules/recording` now importing `modules.pose` for its pose packing
- What the steps cost per frame (scan 2026-11-27, from the Rules thread): a stage runs one node object per player per step, each making a new `Frame` (`trackers/filter_pipeline.py`), about 20 steps a pose in deep_flow and about 45 in white_space, and `WindowTracker.process` writes 18 features times the players under a lock in every stage with a window **(seen)**. Each is small; together they hold the GIL every frame **(deduction)**. Before any fix: the cost of one step and of one window write per frame, from the stages' `Pose <stage>` timers in a run of each app. If the new `Frame` per step is the cost, `pose-data.md` "produce enriched output frames instead" is a rule finding.
- `WindowCorrelation`'s leader score for a pair with no joint read is 0.5 with score 1.0, where `WindowSimilarity` gives 0 with score 0 (found building the correlation's fix, 2026-11-28). Should an unread pair's leader score be NaN with score 0.0 too?
- A gate on jumps (parked, Matthias, 2026-11-28). The estimator takes every measurement the confidence gate lets through **(seen)**; a joint that the detector puts on the other arm or on another player with a high confidence is taken as a move **(deduction**, not seen in a run**)**. It is a node of its own before the estimator (Matthias): what it refuses is a missing value, which the estimator already handles. Two candidates: the textbook validation gate, which compares the miss with what the filter expects and needs tuning (at the table's limit the first poses of the adaptation's test move miss 5 to 15 times too far, **computed**), and tests on a jump's own marks (it comes back after a pose or two, it lands where the twin joint was expected, the limb changes its length, the speed is beyond a body). To measure first: mark the jumps in recordings by their coming back, then count for each candidate how many it catches as they happen and how many real fast moves it refuses. Recordings: deep_flow's six on the PC (one player, video only) and hd_trio's videos for jumps onto another player; the poses are made first by a run of the pose model.

## The rules it touches

- `CLAUDE.md` Composition and wiring, fix a problem where it is made, not where it shows: A
- `CLAUDE.md` Settings, a setting follows the quantity it controls, in a form that is easy to set: A12, A15
- `CLAUDE.md` Naming, one term everywhere it appears: A12, F2, F3
- `CLAUDE.md` Composition, a value derived from pose data is the pipeline's, and so are its settings: the SimCC width, and how much the filter follows it
- `docs.md`, a document is short and states what is built: `POSE_ESTIMATOR_RESEARCH.md` is a source, not a document; where sources live is for the Rules thread
