# Pose

The pose package takes the poses the perception stage hands on and makes them fit for use: cleaned, estimated
once, read on the frames for the analysis and carried to the tick for the display. This document says what is
built and why; what is not built is in [POSE_PLAN.md](POSE_PLAN.md). The reasons behind the estimator and the
crossing come from [POSE_ESTIMATOR_RESEARCH.md](POSE_ESTIMATOR_RESEARCH.md), which links every paper.

## Tuning the estimator

The settings are `PointEstimatorSettings` (a flow app's `pose.smooth.point_estimator`) and
`DeadReckoningInterpolatorSettings` (`pose.lerp.interpolator`).

1. `jitter` first, with `adaptation` `OFF` and a player standing still: change `jitter` until the `nis`
   readout reads about 1.0. It reads about the square of the real jitter over the setting, so 0.25 means the
   setting is twice too high and 4 twice too low.
2. `rest_level`, still with `adaptation` `OFF`: lower it until a still player is calm.
3. `adaptation` `NIS` or `BIAS`, then `motion_level`: raise it until a fast move stops trailing.
4. `max_deviation`: how unsure a point's position may get before it is lost. Lower it and a point that is
   no longer measured goes sooner; see [The score](#the-score).
5. `max_horizon` and `rest_speed` on the tick: the `horizon` readout shows the distance from the newest pose
   to the tick before the cap. `max_horizon` is a limit for outliers and stays above the normal reading;
   where the readout is above it, the points are held at the cap and shown late by the rest.

## The parts

| Part      | Folder       | Does                                                                  |
|-----------|--------------|-----------------------------------------------------------------------|
| Frame     | `frame/`     | a pose: its identity, its stamp and its features; windows of features |
| Features  | `features/`  | the typed values a pose carries, each with scores                     |
| Nodes     | `nodes/`     | one step on one pose: extractors, filters, interpolators, group steps |
| Trackers  | `trackers/`  | a step for every player, each with its own state                      |
| Pipeline  | `pipeline/`  | an app's stages built from its declaration, and the crossing          |
| Window    | `window/`    | the last frames of every scalar feature, per player                   |
| Analytics | `analytics/` | similarity and correlation between players                            |
| Recorder  | `recorder/`  | a stage's poses to HDF5 chunks, and back                              |

## Frames, features and what is missing

A `Frame` is one pose: `track_id`, `cam_id`, `timestamp` and a dict of features keyed by feature class. It is
immutable; a step returns a new frame (`replace`). A feature holds values and a score per element.

Missing data is NaN with score 0.0, and `frame[FeatureType]` never raises: a feature that was not set reads
as its all-NaN dummy. A consumer reads and handles NaN; it does not check for presence.

A feature says what kind it is, and a node asks it: `circular()` for values that wrap (`Angles`, `Azimuth`),
`dimensions()` for 2D points. The node picks its array filter from that (`nodes/_utils/array_class.py`), so a
new feature needs no table entry.

The points exist in two coordinate frames:

| Feature                | Counted in                  | Made by                            |
|------------------------|-----------------------------|------------------------------------|
| `Points2D`             | the pose's box, 0 to 1      | perception; the estimator; a tick  |
| `ImagePoints2D`        | the image, 0 to 1 across it | the estimator; the crossing        |
| `ImagePointVelocity2D` | image sizes per second      | the estimator                      |

`Points2D.to_image(box)` and `ImagePoints2D.to_box(box)` convert between them.

## The pipeline

An app declares its stages in `apps/<app>/pose/pipeline.py` as a `PipelineSpec`; `PosePipeline` builds them.
A step names its node and, where the node works on any feature, the feature:
`PoseStep(nodes.EuroSmoother, settings, Points2D)`. A stage belongs to a clock domain:

- The frame domain runs on the poses perception pushes, on the pose pipeline's thread: RAW, CLEAN, SMOOTH.
- An output domain runs on the consumer's tick: LERP.

The interpolators of a stage are the one crossing from the frame domain to an output domain. A feature
without an interpolator crosses as the newest frame has it. `PosePipeline.pose_at(stage, track_id, time)` reads the
crossing at any time without advancing it, the interpolators' pose before the stage's steps; an interpolator
without such a read (`InterpolatorNode.pose_at` returns None, all but the dead-reckoning one) adds nothing to it. hd_trio places each camera
frame's view by it, at the frame's capture time.

deep_flow and low_flow run this pipeline:

| Stage  | Domain | Steps                                                                                      |
|--------|--------|--------------------------------------------------------------------------------------------|
| RAW    | frame  | none: the poses as perception hands them on                                                |
| CLEAN  | frame  | confidence hysteresis on the points; angles; angle velocity by the frames' difference      |
| SMOOTH | frame  | the point estimator; angles and angle velocity read from its state; motion, symmetry, age  |
| LERP   | output | the points set in the tick's box; angles and angle velocity read from them; motion, eased  |

On the tick nothing is held: a joint the estimator has lost is missing in the points, the angles and the
angle velocities. The motion level is worked out from the tick's angle velocities and eased by the spring
follower (`pose.lerp.spring_follower`); the frame stages keep their moving average, so the stages can be compared.

white_space still runs the pipeline before the estimator: One Euro smoothers in SMOOTH, a PREDICT
stage, and chase interpolators.

### A node reads its settings when it uses them

A node holds no callback on its settings. It reads the fields when it processes a pose, an interpolator at
each frame and tick under its lock. A callback list keeps whoever is on it alive, so a bound node would never
be freed and would need an explicit close.

### A dropped pose

The data pipeline hands a dropped moment on as the players' poses with NaN points. Every step treats that as
any other missing value: the estimator predicts without an update and the tick shows the prediction, and `DualConfidenceFilter` keeps its
hysteresis through a gap shorter than its `reset_gap`.

## The point estimator

`PointEstimator` (`nodes/filters/point_estimator.py`) runs one constant-velocity Kalman filter per coordinate
of every point (`nodes/_utils/array_kalman.py`), vectorized over the points. It does in one model what the
pipeline before it did in three places: smoothing, the velocity, and a missing measurement.

- A valid point updates its filter; a missing one is only predicted, until it is lost
  ([The score](#the-score)); then it starts again at its next measurement, at rest.
- The filter steps with the true time between the frames' stamps, so it behaves alike at 25 and at 50 poses
  a second, to first order.
- It works in the image. In the box a walking player's joints stand still and a jittering box moves every
  point; in the image neither happens.
- A point not measured on a frame is NaN with score 0.0 in that frame's `Points2D`, so the analysis leaves it
  out and gets no prediction. Its state goes on in `ImagePoints2D` and `ImagePointVelocity2D`, predicted, with
  its score, until the point is lost; the crossing reads it there.

### The score

A point has two doubts: whether it is there, which the detector's confidence says, and where it is, which the
filter's uncertainty says. Its score is the two multiplied:

    presence  = the detector's confidence, low-passed over 0.2 s; held while the point is not measured
    certainty = 1 - (deviation / max_deviation)^2, 0 to 1
    score     = presence * certainty

The deviation is the larger of the position's standard deviations in x and y, each as a fraction of the box.
The certainty alone is 0.98 or more for every measured point, at any confidence, which is why the presence is
in it. A point whose certainty reaches 0.0 is lost: its state is cleared. So how long a point that is not
measured is kept follows from how it moved: its uncertainty grows with its level.

The detector's confidence itself still weights each measurement, and the confidence gate in CLEAN reads it; it
is seen by drawing the RAW stage. The pipeline fades nothing for the eye: the pose lines draw their opacity
from the score (`use_scores`) and deep_flow's view layer reads the points' scores.

A synthetic point measured for 3 s and then not, default settings, `adaptation` `NIS`, `max_deviation` 0.05;
moving is 1.5 box heights a second from 0.5 s before the gap:

| Poses a second | Before the gap | Score halved after (s) | Lost after (s) |
|----------------|----------------|------------------------|----------------|
| 25             | still          | 1.8                    | 2.3            |
| 25             | moving         | 0.16                   | 0.20           |
| 12.5           | still          | 1.4                    | 1.8            |
| 12.5           | moving         | 0.16                   | 0.16           |

The times change with the pose rate, since the noise is added per step. A point measured only once is lost at
the next pose without it: its speed is still unknown.

### Noise counted in the box

With `s` the box's width for x and its height for y, low-passed over 0.5 s so the box's own jitter stays out:

    measurement variance   r       = (jitter * s)^2 / score
    acceleration           sigma_a = level * s

The model's error is constant in its crop, so in the image it grows with the box **(deduction)**. Both noises
scale with the box together, so the filter's gain does not depend on the box size: a player far away is
filtered as one nearby. A lower score lowers the gain.

### The level adapts

A fixed level is calm at rest or quick in motion, not both. Each point keeps a level between `rest_level` and
`motion_level`. Every frame it moves in the log domain toward a target, over 0.05 s upward and 0.3 s downward:

    target = rest_level^(1 - u) * motion_level^u,   u = clamp((statistic - low) / (high - low), 0, 1)

| `adaptation` | Statistic                                                                | low, high |
|--------------|--------------------------------------------------------------------------|-----------|
| `OFF`        | none: the rest level always                                              |           |
| `NIS`        | the normalized innovation squared per degree of freedom, over 0.15 s     | 2.0, 4.0  |
| `BIAS`       | the normalized innovation low-passed at 1 Hz, in its standard deviations | 2.6, 5.2  |

The target is continuous on purpose. A rule that holds the level between two thresholds parks it wherever a
raised level has lowered the statistic into the band.

Measured on a synthetic point, default settings (`jitter` 0.005, `rest_level` 0.1, `motion_level` 5.0), 25
poses a second; the move is 0.3 of the box height in 0.2 s:

| Measure                                  | `OFF`  | `NIS`  | `BIAS` |
|------------------------------------------|--------|--------|--------|
| Highest level in the move                | 0.10   | 4.99   | 4.93   |
| Error 0.4 s after the move (box heights) | 0.0540 | 0.0043 | 0.0053 |
| Level 2 s after the move                 | 0.100  | 0.103  | 0.101  |

Still points, the share of the time a level is above twice the rest level, by the real jitter over the setting:

| Real jitter / setting | `OFF` | `NIS` | `BIAS` |
|-----------------------|-------|-------|--------|
| 1.0                   | 0 %   | 0.3 % | 0.0 %  |
| 1.5                   | 0 %   | 56 %  | 2.1 %  |
| 2.0                   | 0 %   | 98 %  | 18 %   |

Neither rule is immune to a `jitter` that is set too low; `NIS` takes it for motion far sooner than `BIAS`.
That is why `jitter` is set first, with the `nis` readout.

## The crossing

`DeadReckoningInterpolator` (`nodes/interpolators/dead_reckoning_interpolator.py`) carries the points to the
tick from the estimator's state: the position at the pose, moved on at the state's velocity, constant speed.
A new frame's correction is eased in, so a frame never jumps. The box crosses as the newest pose has it: it is
estimated once, in perception ([PERCEPTION.md](../perception/PERCEPTION.md#the-perception-stage)), and on the tick it
is only the frame the points are counted in, so it is not carried to the tick's time.

- `max_horizon` is a limit for outliers, 0.1 s: a point is carried at most that far past its pose and held
  there. It is never dropped for the cap. The delay from a pose to the tick swings inside every pose interval,
  so a cap inside that swing holds the point in the last part of almost every interval and lets it go at the
  next pose, a stutter at the pose rate **(deduction)**. Where a prediction at the normal delay looks wrong,
  the cap is not the tool: a shorter delay (a pose on every frame), a fixed small lag on every tick, or
  `rest_speed` are. A touch prediction holds to about 50 ms and overshoots from about 65 ms (Nancel 2016,
  2018), at 120 inputs a second.
- `rest_speed` fades the prediction out on a slow point, where it would show as jitter: none below it, full
  from twice it, linear between. The speed is the point's in the image over the height of the pose's box.
- A point's score on the tick is the pose's, with the score shown before that pose eased out by the same
  blend as the position, so it does not step at a pose.
- A point the estimator carries without a measurement is shown, with its falling score; a lost one is NaN
  with score 0.0.
- `ImagePointVelocity2D` crosses as the newest frame has it: the state's velocity, not the displayed point's.

On the tick, `PointsFromImagePointsExtractor` sets the tick's image points in the tick's box, so
`Points2D.to_image` with that box gives the image points back. The angles and their velocities are then read
from the tick's points once, so the points drawn and the angles sent on agree within a tick.

Measured in -sim on `20261112-125832_measure_v2`, `apps/<app>/data/settings/setup/studio.json`, 20 s, with
`max_horizon` at 0.065 s:

| Measure                                          | deep_flow | low_flow |
|--------------------------------------------------|-----------|----------|
| Latency to SMOOTH, mean (ms)                     | 42.8      | 40.0     |
| Tick to newest pose, mean / 95th percentile (ms) | 63 / 81   | 57 / 74  |
| Ticks past `max_horizon` (65 ms)                 | 44 %      | 29 %     |
| Tick points NaN while present one pose earlier   | 0.025 %   | 0.025 %  |

The same run with `max_horizon` at 0.1 s, the score and the lost joint as described above (`max_deviation`
0.05), nothing held on the tick; 25 poses a second through every stage, 60 ticks a second, no error logged:

| Measure                                                 | deep_flow          | low_flow           |
|---------------------------------------------------------|--------------------|--------------------|
| Latency to SMOOTH, mean (ms)                            | 42.2               | 40.1               |
| Tick to newest pose, mean / 95th percentile (ms)        | 63 / 81            | 57 / 75            |
| Ticks past `max_horizon` (100 ms)                       | 0 %                | 0 %                |
| Tick points NaN while in the state one pose earlier     | 0 %                | 0 %                |
| `nis` readout, mean                                     | 0.50               | 0.55               |
| Confidences in RAW, 5th / 50th / 95th percentile        | 0.50 / 0.90 / 1.00 | 0.50 / 0.90 / 1.00 |
| Scores on the tick, 5th / 50th / 95th percentile        | 0.19 / 0.84 / 0.99 | 0.19 / 0.84 / 0.99 |
| A joint no longer measured stays on the tick (s)        | 0.79, 1.51         | 0.79, 1.50         |

The scores on the tick start from the confidences as CLEAN's gate rescales them (0.4 to 1.0 becomes 0 to 1),
so their low end lies under RAW's. The last row is the two times a joint stopped being measured in the run.

## Angles and their velocities

`AngleExtractor` reads the joint angles from `Points2D`, in the box, scaled to square pixels by
`aspect_ratio`, the box's width over its height. The box is the pose model's input (288 × 384 for RTMPose), on the
PC's crop and the camera's alike, so the app hands it to the extractors: the PC's from the pose model's card
(`ModelCard.aspect_ratio`), the camera's from the pose archive's input size (`input_size` in `modules/camera/oak4`). `AngleCalibrator` maps them from two reference poses.

There are two angle velocities:

| Node                               | How                                                  | Used in      |
|------------------------------------|------------------------------------------------------|--------------|
| `AngleVelocityExtractor`           | the difference between two frames, over their stamps | CLEAN        |
| `AngleVelocityFromPointsExtractor` | the chain rule on the points and their velocity      | SMOOTH, LERP |

The second has no difference between frames, so it adds no noise of its own. It counts the image velocity in
the pose's box, so a box that shifts or resizes evenly turns no angle. It gives the velocity of the geometric
angle, which is the calibrated angle's only while `AngleCalibrator` scales by 1, as its defaults do.

## The spring follower

`SpringFollower` (`nodes/filters/spring_followers.py`) eases a feature with a critically damped spring-damper
per value (`nodes/_utils/array_spring_filter.py`), the model of `utils.SpringFilter` with its damping fixed at
critical: no overshoot on a value that stands still. It has one setting, `follow_time` in ms: the time the
value runs behind a steadily changing input. A step is covered for 59 % after the follow time and for 91 %
after twice it.

It steps with the frames' stamps, on a tick's stage the tick's time, by the spring's exact solution over the
step, so the same setting gives the same result at 60 and at 120 ticks a second. A missing value stays missing
and starts again at rest.

## The nodes that stayed

### One Euro

`EuroSmoother` is two low-pass filters and one rule:

    difference = (raw - previous smoothed) / dt
    difference = low-pass(difference, d_cutoff)
    cutoff     = min_cutoff + cutoff_rise * |difference|
    smoothed   = low-pass(raw, cutoff)

`dt` is the time between the frames' stamps. The difference is signed, so jitter cancels and a move stays.
One frame of a point at 30 poses a second with `min_cutoff` 1.5 and `cutoff_rise` 5: raw 0.52 against
smoothed 0.50 is a difference of 0.02, times 30 is 0.6, low-passed, times 5 adds 3 Hz, so the cutoff is 4.5 Hz.

To tune: stand still and lower `min_cutoff` until the jitter is gone, then move fast and raise `cutoff_rise`
until it stops trailing. Both are in Hz, so they hold at any frame rate. `d_cutoff` 1.0 is the One Euro
default and measured near-optimal. The difference is counted in whatever the smoothed values are (points and
boxes: their 0 to 1; angles and azimuth: the sine and cosine; angle velocity: rad/s; similarity and symmetry:
the score), so `cutoff_rise` values are not comparable between features.

### Chase

`ChaseInterpolator` moves toward its target without ever catching it: each tick it steers its speed toward
the speed that would reach the target in one input interval. `responsiveness` and `friction` are counted per
tick, so the same values follow faster at a higher tick rate.

| Feel   | `responsiveness` | `friction`   | Result                           |
|--------|------------------|--------------|----------------------------------|
| Snappy | 0.4 to 0.6       | 0.05 to 0.08 | quick response, slight overshoot |
| Tight  | 0.3 to 0.4       | 0.03 to 0.05 | balanced, no lag                 |
| Smooth | 0.15 to 0.25     | 0.02 to 0.04 | slower, fluid motion             |
| Floaty | 0.1 to 0.15      | 0.01 to 0.02 | slow, dreamy motion              |

### Sticky fillers

A `StickyFiller` holds the last value for as long as it stays missing, with no time limit. The estimator does
not do that. white_space uses them; deep_flow, low_flow and hd_trio have none (hd_trio's similarity has its group filler, `SimilarityStickyFiller`).

## Windows

`WindowTracker` keeps the last frames of every scalar feature per player, a slot for every frame, a missing
one too. Writing a frame in is a cheap ring-buffer write. A window is built only when someone asks: a
registered callback gets every window each frame, and a pull consumer reads one with `get_window`. So nobody
pays for windows that are not read.

`FeatureWindow.masked_values()` gives NaN wherever a sample is missing or a slot is unfilled; `values` holds 0
there.

## Analytics

| Analysis             | Compares                                                            | Runs           |
|----------------------|---------------------------------------------------------------------|----------------|
| `posture_similarity` | two poses of one frame, by joint distance                           | in the stage   |
| `WindowSimilarity`   | a player's current pose against every pose in another's window      | its own thread |
| `WindowCorrelation`  | two windows by cross-correlation per joint: synchrony and who leads | its own thread |

The two window analytics share `WindowAnalysis`: `submit` keeps only the newest windows, the thread works on
what is there when it is free, and each result goes to the callbacks. A slow analysis skips windows and never
queues them. `SimilarityResultHold` stamps the latest result on the frames. Their window and the correlation's
largest lag are set in seconds and counted in frames at the poses' rate (`input_frequency`), as the window holds a
slot for every frame.

A joint that is missing is left out, not counted as still: both stack `masked_values()`. A pair with no joint
read is NaN with score 0.0.

## The recorder

`PoseRecorder` writes a stage's poses to HDF5 chunks, driven by its settings' `start`, `stop` and `split`
buttons, or called by another recorder (`start(folder)`, `cut(timestamp)`, `stop()`); `stop()` ends a
recording, `close()` is the teardown: it ends a running one and lets go of the settings. `Player` reads them
back. It is not the video recorder of `modules/recording`, which packs the RAW poses with the video.
