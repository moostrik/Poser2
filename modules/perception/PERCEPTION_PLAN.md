# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## Principles

Agreed 2026-12-03 for a clean perception: its models, settings and link with the camera. Every step below follows
from one of them:

- **P1. A device owns what runs on it.** The camera owns its compiled models and its stage lists (model chain,
  depth); perception owns the PC's models. Neither defines the other's.
- **P2. The side that needs something declares it** (dependency inversion). A camera backend declares protocols for
  the live values it reads and the app supplies the objects; the backends (oak4, oakd) import neither perception nor
  the tracker, and perception and the tracker import the camera contract.
- **P3. Structure is wiring, a component's values are settings.** Which components, stages and models an app has is
  chosen in its code (its composition root) and passed through constructors; a component's own values, live or
  `Field.INIT`, are its settings. An app shows a structure choice only on purpose, as one setting (`device`).
- **P4. One settings class per component**, one panel group, in pipeline order; the runner is a component of its own,
  by composition.

Every step updates its call sites in the apps, and a field it removes leaves the saved files in that step; only the
apps' group names and the moves between groups wait for D1 and D2, which move them once. Build order: B1 first (so oak4
no longer imports `PoseModel` when A2 moves it), then A1 to A5, B2, C, D. Each step runs only the tests it needs and
its app; nothing needs a player.

## A. Perception's models and settings

A1. **Names say what comes out** (P4). Today `ModelType` names the runtime, "segmentation" names RVM's matte and
   YOLO26n-seg's masks, "detector" and "estimator" both name models that find points, and `Resolution` guesses a
   model from a size. A class handing on points or boxes is a Detector, one handing on a per-pixel mask a Segmenter;
   its settings class, model enum and runner group carry its name:
   - `PersonDetector`: boxes, and masks with YOLO26n-seg
   - `PoseDetector` (was `PoseEstimator`): a player's points
   - `PersonSegmenter` (was `Segmenter`): a player's matte (RVM)
   - `FaceDetector`: faces and their points (SCRFD, then 2d106det per face), smile's

   `ModelType` becomes `Runtime`.
A2. **The PC's models in one registry** (P1, P3). Today the PC's model facts are spread: `PoseModel` in `modules/pose`
   (put there so the camera could import it), its sizes in `perception/pose/settings.py` (`_MODELS`), the detector as
   `Resolution` with a box layout guessed from a file name; and the model is a panel setting (`PoseModelSettings`).
   `modules/perception/models.py` holds `PersonDetectorModel` (YOLOV8N, YOLO26N, YOLO26N_SEG), `PoseDetectorModel`
   (RTMPOSE_L, RTMPOSE_M), `PersonSegmenterModel` (RVM) and `FaceDetectorModel`, each entry a card: input size, output
   layout, ONNX and TRT names. `PoseModel` moves there by subject as `PoseDetectorModel`. Each model class takes its
   model in its constructor from the app. `Resolution`, the guessed layout, `_MODELS` and `PoseModelSettings` go.
A3. **The runner is a class of its own** (P4). Today each PC model subclasses `ScheduledWorker`/`ModelWorker` and its
   settings `ScheduledWorkerSettings`, so a model's values and the PC's run values share a class. A model class does
   one inference on a batch; the runner runs it on its thread with its own settings, of two kinds as today: one that
   takes turns (`ScheduledRunnerSettings`: runtime, verbose, interval, offset) and one that runs every item, smile's
   face (`RunnerSettings`: runtime, verbose).
A4. **One settings class per component** (P3, P4). Today the chains `ModelWorkerSettings` > `ScheduledWorkerSettings` >
   `PersonDetectorSettings` > `OptionalPersonDetectorSettings` and `FreshnessSettings` > `BoxPredictionSettings` >
   `BoxPredictionPerceptionSettings`, the split-off `PersonDetectorThresholdSettings`, and low_flow's `share=` lists
   and `pc` box. Instead:
   - `PersonDetectorSettings`: confidence, overlap; one object for the camera and the PC
   - `PoseDetectorSettings`: padding; one object for the camera and the PC
   - `PersonSegmenterSettings`: padding, reset enabled, reset interval
   - `RunnerSettings`: one per PC model
   - `PerceptionSettings`: detection timeout, box prediction, its readout

   `CropExtractorSettings` goes: the crop step takes each crop's padding from its model's settings (MMPose sets it in
   the pose model's pipeline).
A5. **Folders by what their files do** (CLAUDE.md Packages). Today `preprocessing/` holds the uploaders, depth alignment, camera sync and
   tracklet straightening, none of which prepares a model's input, and the crop step. The package becomes `runner/`
   (was `engine/`), `person/`, `pose/`, `segmentation/`, `face/` and `upload/` (uploaders, depth alignment, camera
   sync, tracklet straightening); the crop step's two files (`crop.py`, `crop_extractor.py`) sit at the root beside
   `perception.py`. Imports and PERCEPTION.md follow.

## B. The camera

B1. **The camera's stages are its own lists** (P1, P3). Today oak4 takes `model_chain`, `detector_model` and
   `pose_model` apart, which must agree (`require_detector`), keeps its archives keyed by perception's `PoseModel`,
   has the chain and the depth size as panel settings (`model_chain`, `DepthSettings.depth_model`), and shares one
   `ModelChain` in the camera contract, each backend refusing the chains it lacks (`require_model_chain`). The camera
   builds its pipeline from two independent stages, each a list of its own compiled models: `ModelChain` (off;
   persons, YOLO26n; persons and poses, YOLO26n with RTMPose-l; persons, poses and masks, YOLO26n-seg with RTMPose-l;
   the RTMPose-m variants) and `DepthModel` (off, the Neural Depth sizes). Each backend owns its lists (`oak4.ModelChain`, `oakd.ModelChain`: off, persons with YOLOv8n);
   `ModelChain` and `require_model_chain` leave the contract. The app picks one of each in code, passed to the
   camera's constructor: depth runs exactly when it passes a `DepthModel`, and `DepthSettings` keeps only the live
   filters, taken beside it. `detector_model`, `pose_model`, `require_detector` and `depth_model` go; the camera keeps
   its archives keyed by its own chain and reads each input size off the archive. Follow: `scripts/oak4_compile.py`, `scripts/oak4_crops.py`,
   `oak4/tests/test_model_archives.py`, OAK4.md, CAMERA.md.
B2. **The camera reads the live values through its own protocols** (P2). Today oak4 imports `PoseModel` from
   `modules/pose` and `PerCamTrackerSettings` with the picker's functions from `modules/tracker` (a package loop). The
   backend declares a protocol per thing it reads live: the detector's thresholds (today `DetectorSettings`), the
   crop's padding (today `CropSettings`), and the player picker: its gates, timeout and functions, whose source the
   crop Script embeds (`inspect.getsource`, `pose_crop.py`). The app hands it the `PersonDetectorSettings` and
   `PoseDetectorSettings` objects the PC uses and the tracker's picker. A guard test in `tests/test_layering.py`
   fails when a camera backend imports perception or the tracker.

## C. The masks

C1. **The guided filter is a render step** (where it belongs: the render holds the frame and the crops). Today perception refines
   the camera's masks mid-pipeline (`CameraSegmenter`: its own `MaskJoin`, a crop cut, a CUDA guided filter), while
   deep_flow already refines its depth mask in the render (`GuidedFilter` shader, `view_mask.py`). Perception hands
   the camera's masks on unfiltered (one per slot over the frame), the perception frame join pairs them with their
   frame (their own `PerceptionFrame` entry beside RVM's `Masks`), and low_flow's view stage takes both shapes: a frame mask is cut at the player's crop and refined by
   deep_flow's shader (settings there: enabled, radius, epsilon); RVM's per-crop matte passes as today.
   `CameraSegmenter`, `MaskJoin`, `guided_filter.py`, `MaskProducer` and `CameraSegmenterSettings` go.
C2. **The PC runs YOLO26n-seg too** (P1: every model the camera runs exists on the PC). Export it with the camera's
   one-to-one head and mask prototypes (as H2 did for YOLO26n), low_flow's three engines, masks decoded on the GPU as
   the camera's. No app wires it yet: low_flow takes the camera's masks on CAMERA and RVM on PC.

## D. The apps

D1. **low_flow shows one structure choice, `device`** (P3, P4). Today `pose_producer` names poses but picks where the
   whole perception runs, and RECORDED is invalid live (`running_producer_type` falls back to PC) and adds in replay
   only the PC re-finding players in recorded frames, against "replay behaves exactly like the camera". low_flow's
   setting `device`, enum `PerceptionDevice` (PC, CAMERA), "Where the perception runs"; RECORDED,
   `running_producer_type` and `producer_type.py`'s other switches go into the wiring. The tab: `device`, then
   `person_detector`, `person_detector_runner`, `tracker`, `pose_detector`, `pose_detector_runner`,
   `person_segmenter`, `person_segmenter_runner`, `perception_frame_join`; CAMERA greys every runner group and
   `person_segmenter`. The saved keys move here, once. LOW_FLOW.md, PERCEPTION.md, RECORDING.md and TRACKER.md follow.
D2. **The other apps follow** (P3, P4). deep_flow: `person_detector`, `tracker`, `pose_detector`, its chain and depth
   model in code. hd_trio and white_space: today `model_chain` and the PC detector's `enabled` both pick where the
   players are found and can disagree; one `device` setting (CAMERA, the OAK-D's YOLOv8n; PC, `PersonDetector`)
   replaces them, then their models and runners (`person_segmenter` in hd_trio). smile: `FaceDetector` with its
   runner. Each app's saved keys move here, once, checked by its settings-file test.

Checks, per step:
- B1: oak4 tests (`test_pipeline`, `test_model_archives`, `test_pose_crop`) in `.venv`, oakd tests in `.venv-oakd`;
  deep_flow `-sim` fed through the OAK4 on DeepMeasurement with depth: poses, drops and arrival against H's baseline.
- A1 to A5: perception's and pose's unit tests; low_flow `-sim` on PC with LowMeasure: poses, RVM masks and model
  times against a run before the change.
- B2: the new guard test and oak4's `test_control`; low_flow `-sim` on CAMERA, fed: confidence and padding changed in
  the panel reach the camera (its control log).
- C1: the render's tests; low_flow on CAMERA: the mask's time against today's, its edges judged by eye (Matthias).
- C2: a probe on one recording: the PC's YOLO26n-seg masks against the camera's (mask IoU, time).
- D1, D2: each app's settings-file test; low_flow on both devices, deep_flow, white_space and hd_trio on both devices
  with their show recordings, smile start.
- End: the full suite and pyright in both venvs; he judges the panels.

LowMeasure holds PC poses, unstraightened, and is to be re-recorded through the OAK4; until then the CAMERA runs feed it
to the camera.

## Owed

- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `device` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

Rules it touches: CLAUDE.md Settings "Prefer one settings class for a component's own settings"; Composition (prefer composition over inheritance: the runner); Naming (renamed everywhere in one change); Imports (a package is its subject; no moves for import reasons); API evolution (no parallel paths); `.claude/rules/panels.md` (a group per class, in pipeline order); the camera module imports neither perception nor the tracker.
