# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## Principles

Agreed 2026-12-03 for a clean perception: its models, settings and link with the camera. Every step below follows
from one of them:

- **P1. A device owns what runs on it.** The camera owns its compiled models and its stage lists (model chain,
  depth); perception owns the PC's models. Neither defines the other's.
- **P2. Each pipeline owns its settings.** The camera's pipeline has its settings classes in the camera package, one
  per component it runs; the PC's pipeline has its own in perception. No settings object goes from one pipeline to
  the other: an app with one pipeline shows only its groups, and low_flow, which holds both, shows both. The
  backends (oak4, oakd) import neither perception, the tracker nor `modules/pose`; perception and the tracker import
  the camera contract. Where both pipelines run the same rule, each holds its own copy, and the parity guards
  (`tests/test_parity.py`) keep them equal.
- **P3. Structure is wiring, a component's values are settings.** Which components, stages and models an app has is
  chosen in its code (its composition root) and passed through constructors; a component's own values, live or
  `Field.INIT`, are its settings. An app shows a structure choice only on purpose, as one setting (`device`).
- **P4. One settings class per component**, one panel group, in pipeline order; the runner is a component of its own,
  by composition.

LowMeasure holds PC poses, unstraightened, and is to be re-recorded through the OAK4; until then the CAMERA runs feed it
to the camera.

## A. How the flow apps wire perception, and its readout

Agreed 2026-12-05. Each app's camera pipeline class (`camera_pipeline.py`) builds the chain on the camera and ends
at its receivers; everything after it sits in the apps' `main.py`.

1. **Baseline through the apps.** Problem **(seen)**: the camera's pipeline was rebuilt per app (camera thread,
   2026-12-05) and its latency was last measured with the probe (fed, pose model l: image arrival 14.5 to 17.5 ms,
   pose arrival 29.4 ms, w8a16), not through the apps, whose wiring this topic changes. Do: deep_flow and low_flow
   (`device` CAMERA) fed from their `-sim` default recordings, and low_flow on PC replaying LowMeasure (no camera),
   about a minute each, 5 s between OAK4 runs, timing after the first 10 s. Read: the image's arrival on the PC, the
   camera's video `StreamMeter` latency (ms, capture to arrival); the pose's arrival, the RAW pose latency series
   (ms); drops (0 expected). These are the before numbers; the same runs after step 4 are the after numbers, with
   players, poses and masks as before. Both go in TIMING.md (OAK4.md where they are the camera's). The runs use the
   camera: only on his go, with his word that it is free.
2. **One class per route, in the app.** Problem **(seen)**: low_flow's `main.py` builds the PC chain in
   `_pc_perception` and takes the camera's results in `_camera_perception`; both flow apps make the pose producer and
   keep each camera's players in `main.py` (`_on_tracklets`; low_flow also `_on_players`, deep_flow inline in `__init__`). On CAMERA low_flow
   still builds the PC's `Perception` with an empty `CropExtractor` only to pass the camera's poses through. Fix:
   - `camera_perception.py` in deep_flow and in low_flow (each app its own, pipelines are built whole): takes the
     camera's results onto the PC, fed by its camera pipelines or, in a replay, by `replay.Camera`: the players from
     the tracklets, the poses through `CameraPoseProducer`, the masks for the frame join.
   - `pc_perception.py` in low_flow: the whole PC chain (PersonDetector, OC-SORT per camera, PerCamTracker,
     CropExtractor, PoseDetector, PersonSegmenter, `Perception`).
   - Both hand out the same three things: the players, the pose sets, and the results the frame join waits for. In
     low_flow a small protocol says so; `main.py` reads `device` once, builds one class and wires its outputs. The two
     share no code; the empty `CropExtractor` on CAMERA goes.
3. **The joins stay in `main.py`.** `PerceptionFrameJoin` and the pose pipeline join perception with the uploader and
   the render, so `main.py` wires them; the route class says what the join waits for (`Masks`, `FrameMasks`, `Depth`).
4. **Perception readout.** Problem **(seen)**: the tracker and pose rates left the cameras' readings
   (CAMERA_PLAN), and nothing shows the rate of perception's outputs or judges a camera that delivers no players or
   poses (`PerceptionFrameJoinSettings` and `PosePipelineSettings` have rates and latencies only). Fix, from the
   camera contract's existing parts (`StreamMeter`, `StreamSettings`: rate, capture-to-arrival latency, and
   `StreamMeter`'s own `health` verdict against `requested_fps`), no new meter:
   - Each route class gives each of its outputs (players, poses, masks) one `StreamSettings` group, fed by one
     `StreamMeter` per camera, the worst camera's shown; updated on the render tick. The groups sit in the perception
     tab after the stages whose outputs they measure.
   - The verdict is `StreamMeter`'s: an output that stops measures 0 fps and shows amber; red stays the camera's
     (not running).
   - Requested rate: the camera's `requested_fps`, divided by the runner's `interval` for an output that runs every
     n-th frame (the PC's poses at interval 2).
   - A meter counts every frame the output answered, an empty answer included, so an empty room is not a fault. The
     camera sends a pose message for every frame (seen, parity run: 1734 of 1734); whether the PC's pose sets and
     masks answer a frame without a player (RVM's masks are asked only with a player, `_on_masks_asked`) is confirmed
     at the build, and the PC route meters what it was asked.
   - Where the time series already samples a value (pose latency at RAW, segmentation time on the PC), it stays; the
     readout adds the players' rate and latency, the pose rate and the mask rate on both routes.

Checks (besides step 1's runs): the readout's rates against the run's frame counts (players about once a frame,
poses at fps / interval), green with a player and with an empty room.

Changes with it: LOW_FLOW.md, deep_flow's document, PERCEPTION.md, and both apps' setup files for the new groups
(settings schema and preset files in sync).

## Owed

- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `device` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

Rules it touches: CLAUDE.md Settings "Prefer one settings class for a component's own settings"; Composition (prefer composition over inheritance: the runner); Naming (renamed everywhere in one change); Imports (a package is its subject; no moves for import reasons); API evolution (no parallel paths); `.claude/rules/panels.md` (a group per class, in pipeline order); the camera module imports neither perception nor the tracker; each pipeline owns its settings, none handed across.
