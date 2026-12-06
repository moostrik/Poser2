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

## A. One answer per image, and one readout helper

Agreed 2026-12-06, after the flow apps' perception routes and readout were built.

1. **RVM answers every image.** Problem **(seen)**: on the PC route RVM runs only on an image the crop step cut a
   player from, with the segmenter enabled, and stays silent otherwise; so the crop step's `add_asked_callback`
   tells the frame join per image whether masks come (`PcPerception._on_masks_asked` to
   `PerceptionFrameJoin.expect`), through `PerceptionRoute.add_asked_callback`, which does nothing on the camera
   route; and the PC readout counts an image without a player as answered when asked. hd_trio **(seen)** asks the
   same way for its Crops, Masks and Poses (`_on_asked`). Fix: every PC result comes once per image, keeping "not
   searched" apart from "nobody", as the recording format does (`null` not asked, `{}` nobody): `None` when its model
   did not run on the image (off, or not its turn); an empty set when it ran and the tracker held no player; the
   results as now otherwise. The crop step calls each crop's set callbacks on every set, with every camera's capture
   time, the poses `None` off its model's turn; each model takes every set through its runner, so it answers every
   camera in capture order. Then `add_asked_callback` (crop step, `PcPerception`, `PerceptionRoute`, hd_trio),
   `PerceptionFrameJoin.expect`, `PerceptionResult.per_image` and the readout's special case go: the join waits for
   every type it was made with. The camera's `FrameMasks` **(seen)** need nothing: its detector runs on every frame,
   one comes per frame, empty slots with nobody, and a missing one is a drop.
2. **One readout helper.** Problem **(seen)**: the function that updates one output's per-camera `StreamMeter`s and
   shows the worst camera is written twice: `apps/low_flow/perception_readout.py` `update_readout` and a copy in
   `apps/deep_flow/camera_perception.py`. It is about stream meters, not an app: it goes once beside `StreamMeter` in
   `modules/camera` and both apps call it; `apps/low_flow/perception_readout.py` goes.

Checks: low_flow `-sim` on PC (replay) and on CAMERA (fed), deep_flow `-sim` fed, 5 s between OAK4 runs, a minute
each after 10 s: masks into the join one per image, players, poses and timings as in TIMING.md "The flow apps'
perception wiring"; the readout green with a player and with an empty stretch; camera tests for the helper. hd_trio
`-sim` (`.venv-oakd`) with its perception frames' rate and latency: a recording without tracklets plays through the
OAK-Ds with replay off, so without an OAK-D connected a recording with tracklets in replay.

Changes with it: LOW_FLOW.md "The perception routes", HD_TRIO.md, PERCEPTION.md, CAMERA.md (the helper), the crop
step's, the models' and the frame join's tests.

LowMeasure holds PC poses, unstraightened, and is to be re-recorded through the OAK4; until then the CAMERA runs feed it
to the camera.

## Owed

- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `device` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

Rules it touches: CLAUDE.md Settings "Prefer one settings class for a component's own settings"; Composition (prefer composition over inheritance: the runner); Naming (renamed everywhere in one change); Imports (a package is its subject; no moves for import reasons); API evolution (no parallel paths); `.claude/rules/panels.md` (a group per class, in pipeline order); the camera module imports neither perception nor the tracker; each pipeline owns its settings, none handed across.
