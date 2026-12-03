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
  the camera contract. Where both pipelines run the same rule, each holds its own copy, and the parity guards (B1)
  keep them equal.
- **P3. Structure is wiring, a component's values are settings.** Which components, stages and models an app has is
  chosen in its code (its composition root) and passed through constructors; a component's own values, live or
  `Field.INIT`, are its settings. An app shows a structure choice only on purpose, as one setting (`device`).
- **P4. One settings class per component**, one panel group, in pipeline order; the runner is a component of its own,
  by composition.

Every step updates its call sites in the apps, and a field it removes leaves the saved files in that step; only the
apps' group names and the moves between groups wait for A1, which moves them once. Build order: A, B. Each
step runs only the tests it needs and its app; nothing needs a player.

## A. The apps

A1. **The other apps follow** (P2, P3, P4). deep_flow: its chain and depth model in code. hd_trio and white_space have one pipeline each, the one their settings files run
   today (hd_trio `studio`, `umu`; white_space `public`, `studio`: `model_chain` PERSONS, the PC detector off): the
   OAK-D finds the players (YOLOv8n and its tracker), its `PERSONS` chain chosen in code, its thresholds in
   `camera_person_detector`. Today `model_chain` and the PC detector's `enabled` both pick where the players are
   found and can disagree; `model_chain` leaves their settings, and their PC person detector, its `enabled` and their
   OC-SORT trackers go (OC-SORT stays in `modules/tracker` for low_flow); a recording without tracklets plays through
   the OAK-D (`-sim`, replay off). Then their models and runners (`person_segmenter` in hd_trio). smile:
   `FaceDetector` with its runner. Each app's saved keys move here, once, checked by its settings-file test.

## B. Parity

Both pipelines run the same parts, each its own copy: the person detector (YOLO26n, its confidence and overlap, the
suppression), the tracker (the device's against `OcSortTracker`, each its own `LOST_TIME`), the picker (its gates and order), a
player's end (the stay timeout, a removed track), the crop (`crop_rectangle` against `CropExtractor`: padding, the
model's aspect), the lost player's crop box (oak4's against `pose_box`), the pose model (RTMPose-L, the camera's
w8a16 against the PC's FP16), and the mask model (YOLO26n-seg). The straightening shares one source
(`modules/camera`'s geometry) and needs no guard.

B1. **Parity guards** (P1, P2). Today nothing fails when the two copies of a rule drift apart. In the top-level
   `tests/`, beside the layering and glossary guards, no app involved:
   - a differential test that feeds the same scripted players (new, lost, near the edge, ending) to the camera's and
     the PC's version of each plain rule (picker, crop rectangle, lost player's crop box, player end), the camera's run
     from the Script's source as the device runs it, and fails on any difference; it also checks that both sides'
     default values (gates, timeout, padding, confidence, overlap) and their `LOST_TIME` are equal
   - a comparison script (`scripts/`) that feeds one recording through the camera's chain and through the PC's
     pipeline, modules only, and reports how far apart the boxes, the keypoints and the players' start and end are;
     run when either side's model or values change

Checks, per step:
- A1: each app's settings-file test; deep_flow, white_space and hd_trio with their show recordings, smile start.
- B1: the differential test in the full suite; the comparison script once on LowMeasure, its figures in TIMING.md.
- End: the full suite and pyright in both venvs; he judges the panels.

LowMeasure holds PC poses, unstraightened, and is to be re-recorded through the OAK4; until then the CAMERA runs feed it
to the camera.

## Owed

- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `device` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

Rules it touches: CLAUDE.md Settings "Prefer one settings class for a component's own settings"; Composition (prefer composition over inheritance: the runner); Naming (renamed everywhere in one change); Imports (a package is its subject; no moves for import reasons); API evolution (no parallel paths); `.claude/rules/panels.md` (a group per class, in pipeline order); the camera module imports neither perception nor the tracker; each pipeline owns its settings, none handed across.
