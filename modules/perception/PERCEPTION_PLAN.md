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
  the other: an app with one pipeline shows only its groups, and low_flow, which holds both, may make the two equal
  by sharing values by path in its own settings. The backends (oak4, oakd) import neither perception nor the
  tracker; the app hands the camera the tracker's picker functions, and perception and the tracker import the
  camera contract.
- **P3. Structure is wiring, a component's values are settings.** Which components, stages and models an app has is
  chosen in its code (its composition root) and passed through constructors; a component's own values, live or
  `Field.INIT`, are its settings. An app shows a structure choice only on purpose, as one setting (`device`).
- **P4. One settings class per component**, one panel group, in pipeline order; the runner is a component of its own,
  by composition.

Every step updates its call sites in the apps, and a field it removes leaves the saved files in that step; only the
apps' group names and the moves between groups wait for D1 and D2, which move them once. Build order: A1 to A3, B,
C, D. Each step runs only the tests it needs and its app; nothing needs a player.

## A. Perception's models and settings

A1. **The runner is a class of its own** (P4). Today each PC model subclasses `ScheduledWorker`/`ModelWorker` and its
   settings `ScheduledWorkerSettings`, so a model's values and the PC's run values share a class. A model class does
   one inference on a batch; the runner runs it on its thread with its own settings, of two kinds as today: one that
   takes turns (`ScheduledRunnerSettings`: runtime, verbose, interval, offset) and one that runs every item, smile's
   face (`RunnerSettings`: runtime, verbose).
A2. **One settings class per component** (P3, P4). Today the chains `ModelWorkerSettings` > `ScheduledWorkerSettings` >
   `PersonDetectorSettings` > `OptionalPersonDetectorSettings` and `FreshnessSettings` > `BoxPredictionSettings` >
   `BoxPredictionPerceptionSettings`, the split-off `PersonDetectorThresholdSettings`, and low_flow's `share=` lists
   and `pc` box. Instead:
   - `PersonDetectorSettings`: confidence, overlap; the PC's detector only
   - `PoseDetectorSettings`: padding; the PC's pose model only
   - `PersonSegmenterSettings`: padding, reset enabled, reset interval
   - `RunnerSettings`: one per PC model
   - `PerceptionSettings`: detection timeout, box prediction, its readout

   `CropExtractorSettings` goes: the crop step takes each crop's padding from its model's settings (MMPose sets it in
   the pose model's pipeline).
A3. **Folders by what their files do** (CLAUDE.md Packages). Today `preprocessing/` holds the uploaders, depth alignment, camera sync and
   tracklet straightening, none of which prepares a model's input, and the crop step. The package becomes `runner/`
   (was `engine/`), `person/`, `pose/`, `segmentation/`, `face/` and `upload/` (uploaders, depth alignment, camera
   sync, tracklet straightening); the crop step's two files (`crop.py`, `crop_extractor.py`) sit at the root beside
   `perception.py`. Imports and PERCEPTION.md follow.

## B. The camera

B1. **The camera's pipeline owns its settings** (P2, P4). Today the camera reads the PC's objects: the detector's
   thresholds through the `DetectorSettings` protocol, the crop's padding through `CropSettings`, and oak4 imports
   `PerCamTrackerSettings` with the picker's functions from `modules/tracker` (a package loop). The camera package
   holds a settings class per component it runs, as a reader of the device:
   - `CameraPersonDetectorSettings` (`oak_device`, both OAKs detect): confidence, overlap
   - `CameraPoseCropSettings` (oak4, `pose_crop.py`): padding, the picker's gates and its timeout

   The protocols and oak4's tracker import go. The app still hands in the tracker's picker functions (and
   `pose_box`), whose source the crop Script embeds (`inspect.getsource`). deep_flow, hd_trio and white_space show
   these groups for their camera's pipeline; low_flow shows both pipelines' and may share their values by path. A
   guard test in `tests/test_layering.py` fails when a camera backend imports perception or the tracker.
B2. **Two trackers, one per route** (P2, P3). Today `PerCamTracker` serves both routes by its `camera_picks` flag:
   it picks the players with its gates, or takes the camera's picks, and reads `PerCamTrackerSettings` either way.
   Instead `PerCamTracker` picks the players (the PC's route, its gates in `PerCamTrackerSettings`), and a small
   `CameraPlayerTracker` takes the camera's picked players and ends them on the timeout (the camera's route, its
   timeout in `CameraPoseCropSettings`). What both do (slots, statuses, the timeout, handing tracklets on) is written
   once and used by both. Each app builds the one its pipeline needs. `pick_players` stays in the tracker, handed to
   the camera by the app; `OcSortTracker` is unchanged.
B3. **oak4 imports nothing from `modules/pose`** (P1, P2). Today oak4 takes `NUM_KEYPOINTS` and `pose_box` from
   `modules/pose`. The camera reads its keypoint count from its own chain list (`CHAINS`), and the app hands it
   `pose_box` with the picker's functions; `pose_box` stays in `modules/pose`. The guard test covers `modules/pose`
   for the camera backends too.

## C. The masks

C1. **The guided filter is a render step** (where it belongs: the render holds the frame and the crops). Today perception refines
   the camera's masks mid-pipeline (`CameraSegmenter`: its own `MaskJoin`, a crop cut, a CUDA guided filter), while
   deep_flow already refines its depth mask in the render (`GuidedFilter` shader, `view_mask.py`). Perception hands
   the camera's masks on unfiltered (one per slot over the frame), the perception frame join pairs them with their
   frame (their own `PerceptionFrame` entry beside RVM's `Masks`), and low_flow's view stage takes both shapes: a frame mask is cut at the player's crop and refined by
   deep_flow's shader (settings there: enabled, radius, epsilon); RVM's per-crop matte passes as today.
   `CameraSegmenter`, `MaskJoin`, `guided_filter.py`, `MaskProducer` and `CameraSegmenterSettings` go.
C2. **The PC runs YOLO26n-seg too** (P1: every model the camera runs exists on the PC). Export it with the camera's
   one-to-one head and mask prototypes (as H2 did for YOLO26n), its card `YOLO26N_SEG` in `models.py`, low_flow's
   three engines, masks decoded on the GPU as the camera's. No app wires it yet: low_flow takes the camera's masks on CAMERA and RVM on PC.

## D. The apps

D1. **low_flow shows one structure choice, `device`** (P3, P4). Today `pose_producer` names poses but picks where the
   whole perception runs, and RECORDED is invalid live (`running_producer_type` falls back to PC) and adds in replay
   only the PC re-finding players in recorded frames, against "replay behaves exactly like the camera". low_flow's
   setting `device`, enum `PerceptionDevice` (PC, CAMERA), "Where the perception runs"; RECORDED,
   `running_producer_type` and `producer_type.py`'s other switches go into the wiring. The tab: `device`, the camera's
   `camera_person_detector` and `camera_pose_crop`, then the PC's `person_detector`, `person_detector_runner`, `tracker`,
   `pose_detector`, `pose_detector_runner`, `person_segmenter`, `person_segmenter_runner`, `perception_frame_join`;
   CAMERA greys the PC's runner groups and `person_segmenter`, PC the camera's groups; their thresholds and paddings
   may be shared by path. main asks `device` once and builds one of two lists, each reading top to bottom as one
   pipeline: PC (the detector, the OC-SORT trackers, `PerCamTracker`, the crop step, the pose detector, RVM) or
   CAMERA (the camera with its chain, `CameraPlayerTracker`, its tracklets, poses and masks); what both share is
   built once outside them, and `producer_type.py`'s switches go. The saved keys move here, once. LOW_FLOW.md,
   PERCEPTION.md, RECORDING.md and TRACKER.md follow.
D2. **The other apps follow** (P2, P3, P4). deep_flow: `camera_person_detector`, `camera_pose_crop`, its
   chain and depth model in code. hd_trio and white_space have one pipeline each, the one their settings files run
   today (hd_trio `studio`, `umu`; white_space `public`, `studio`: `model_chain` PERSONS, the PC detector off): the
   OAK-D finds the players (YOLOv8n and its tracker), its `PERSONS` chain chosen in code, its thresholds in
   `camera_person_detector`. Today `model_chain` and the PC detector's `enabled` both pick where the players are
   found and can disagree; `model_chain` leaves their settings, and their PC person detector, its `enabled` and their
   OC-SORT trackers go (OC-SORT stays in `modules/tracker` for low_flow); a recording without tracklets plays through
   the OAK-D (`-sim`, replay off). Then their models and runners (`person_segmenter` in hd_trio). smile:
   `FaceDetector` with its runner. Each app's saved keys move here, once, checked by its settings-file test.

Checks, per step:
- A1 to A3: perception's and pose's unit tests; low_flow `-sim` on PC with LowMeasure: poses, RVM masks and model
  times against a run before the change.
- B1 to B3: the new guard test, the tracker's tests and oak4's `test_control`; low_flow `-sim` on CAMERA, fed: the
  camera's confidence and padding changed in the panel reach the camera (its control log).
- C1: the render's tests; low_flow on CAMERA: the mask's time against today's, its edges judged by eye (Matthias).
- C2: a probe on one recording: the PC's YOLO26n-seg masks against the camera's (mask IoU, time).
- D1, D2: each app's settings-file test; low_flow on both devices, deep_flow, white_space and hd_trio
  with their show recordings, smile start.
- End: the full suite and pyright in both venvs; he judges the panels.

LowMeasure holds PC poses, unstraightened, and is to be re-recorded through the OAK4; until then the CAMERA runs feed it
to the camera.

## Owed

- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `device` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

Rules it touches: CLAUDE.md Settings "Prefer one settings class for a component's own settings"; Composition (prefer composition over inheritance: the runner); Naming (renamed everywhere in one change); Imports (a package is its subject; no moves for import reasons); API evolution (no parallel paths); `.claude/rules/panels.md` (a group per class, in pipeline order); the camera module imports neither perception nor the tracker; each pipeline owns its settings, none handed across.
