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

## Owed

- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `device` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

## A. The package scan's fixes (2026-12-06)

Proposed by the package scan; none is built. **(seen)**: read in the code; **(deduction)**: inferred.

- **A1. The crop step has one name.** The class is `CropExtractor` (`crop_extractor.py`,
  `tests/test_crop_extractor.py`), while the documents, the `CropStep` protocol and `tests/test_crop_step.py` call it
  the crop step **(seen)**. Rename the class to `CropStep` in `crop_step.py` and merge the two test files into
  `tests/test_crop_step.py`. The protocol in `perception.py` that `Perception` takes stays, named after what
  `Perception` needs from it, as `PoseProducer` is: `CropProducer`; `FakeCrops` keeps filling it. Call sites and
  documents in the same change: the three apps (`hd_trio/main.py`, `low_flow/pc_perception.py`,
  `white_space/main.py`); the scripts `oak4_crops.py`, `oak4_probe.py`, `perception_parity.py`,
  `gpu_input_timing.py`; `tests/test_parity.py`; the comment in `modules/camera/oak4/tests/test_pose_crop.py`;
  HD_TRIO.md, `modules/flow/INPUT_THREADS.md` and PERCEPTION.md. Check: the crop tests, `test_schedule` and the
  parity guards in `tests/`.
- **A2. The crop step's image callbacks go.** Today every model and app takes the crop step's set callbacks; only the
  tests still register `add_image_callback`, a second channel that hears a subset of what the set callbacks hear
  **(seen)**. Remove `add_image_callback`, its `_callbacks` and `crop.ImageCallback`; the tests read the set
  callbacks. Check: the crop tests, `test_schedule` and the parity guards in `tests/`.
- **A3. A crop is a dataclass.** `Crop` is a positional tuple (settings, width, height, model), read as `c[0]` and
  `for settings, _, _, _ in`, and each crop's callbacks are keyed by `id(settings)` **(seen)**; a reader cannot see
  what a crop holds. Make `Crop` a frozen dataclass with named fields in `crop.py`, with `CropSettings` and
  `CropModel` beside it, and key the callbacks by the crop's settings through one lookup (`_key`), no tuple
  unpacking. The tuple's call sites: `hd_trio/main.py`, `low_flow/pc_perception.py`, `white_space/main.py`,
  `scripts/oak4_crops.py`, `scripts/oak4_probe.py`, `tests/test_schedule.py` and `crop_of` in
  `tests/test_crop_step.py`. Check: the crop tests, `test_schedule` and the parity guards in `tests/`.
- **A4. Players past a model's largest batch are left out in the crop step.** `PoseDetector.submit` and
  `PersonSegmenter.submit` each cut the same set of crops at their `max_batch`, and differ where they should not: the
  segmenter logs a warning on every batch past its largest (`logger.warning`, unpaced, not counted in the panel's
  drop tally), where the pose model counts it with a `DropWarning` **(seen)**; the crops past the batch are cut on
  the GPU for nothing. The crop step cuts each crop only up to its model's largest batch and counts the players it
  leaves out, one `DropWarning` per crop; those players go on with their crop None, which the models already handle.
  The segmenter's warning goes. A test copied from the pose model's
  `test_a_player_past_the_largest_batch_is_counted_and_goes_on_without_points`. Check: the crop tests, the pose and
  segmenter tests.
- **A5. The uploaders' tracklets written once.** `SerialUploader` and `BatchUploader` each hold the same tracklet path
  (`submit_tracklets`, the tracklet half of `_run` and `_dropped`, the early warning, the wait timer)
  **(seen)**. `TrackletStraightening` takes the counting of tracklets before a frame and hands back the message
  straightened or emptied; the uploaders keep only their callbacks. Their queue keys (`'tracklets'`, `'sets'`) and
  the staging keys (`'depth'`, `'confidence'`) become a plain `Enum` **(seen)**: they index nothing, and an `IntEnum`
  would equal an integer, so `(cam_id, kind)` could equal a two-camera stack's key in the shared `StagingPool`. Their docstrings drop the "capture
  callbacks" neither class has **(seen)**. Check: the uploader and straightening tests.
- **A6. PERCEPTION.md matches the code.** Stale today **(seen)**: "Without settings (deep_flow, low_flow)": deep_flow
  builds no `Perception`; the lost player's pose box "in low_flow and deep_flow": only low_flow's PC route calls
  `set_last_poses`; "The app makes the one it runs with (the camera's poses)": `Perception` is only ever given the
  pose model, as `PoseProducer`'s docstring should say too; "the finished callbacks get the item as dropped": both
  uploaders hand a finished image nothing when the wait fails (only the depth goes on as dropped); the link
  `TIMING.md#the-cameras-model-pipeline-against-the-pcs` points at no heading ("The camera pipeline against the
  PC's"). low_flow's two routes and their `device` table are LOW_FLOW.md's *The perception routes*: link there.
  Check: pyright.
- **A7. Every field shown has its line.** `PersonSegmenterSettings.enabled` and `RunnerSettings.verbose` have no
  description, `FaceDetectorSettings` no docstring **(seen)**; the panel shows them bare. Check: pyright.
- **A8. The runner's tree and small form.** `runner/` names its settings file `runner_settings.py` where every other
  subpackage has `settings.py`, and keeps `ort_runtime.py` and `trt_runtime.py` beside the only engine that uses each
  **(seen)**: rename to `settings.py`, fold each runtime into its engine's file. With it: the unused `Frame` import in
  `pose/pose_detector.py`, the `source` module exported by `upload/__init__.py` and the root that no package reads,
  `TrackletStraightening` exported by `upload/__init__.py` for nobody outside, and `perception_frame.py`'s two `from
  modules.pose` lines as one **(seen)**. Check: the runner tests.
- **A9. The face's points by their names.** `Face.kps` and `Face.eye_dist` abbreviate keypoints and the eye distance
  in `face/`, `face/tests/data/face_expected.json` and smile's `FaceObservation` and `Mark` fields **(seen)**. Rename
  to `keypoints` and `eye_distance` everywhere in one change. Check: the face and smile tests.
- **A10. The detectors mark tensors read on another stream.** `PoseDetector`, `PersonDetector` and `FaceDetector`
  read tensors made on another stream without `record_stream`; each holds them until its stream has synchronized,
  safe today **(seen; safe: deduction)**, but freed early if a later change lets go sooner. Mark each such tensor with
  `record_stream` on the stream that reads it, as `.claude/rules/perception.md` says. Check: pyright.
- **A11. The principles leave the plan.** P1–P4 above describe the built design, and a plan holds only what is left
  **(seen)**. P1's and P2's camera parts go to CAMERA.md, the rest to PERCEPTION.md; the Principles section here
  goes. Check: pyright.

Open question: should a reader of finished images hear a dropped image as missing? Today neither a queue drop nor a
failed upload wait reaches it **(seen)**.

Rules topic A touches:
- CLAUDE.md Naming: name a concept by its textbook word, one word everywhere (A1, A9)
- CLAUDE.md Naming: never reject a name because its word names something else; qualify it where the two meet (A1)
- CLAUDE.md API evolution: remove obsolete pathways instead of leaving parallel legacy ones (A2)
- CLAUDE.md Packages: inside a package, prefer writing code that does the same once (A4, A5)
- CLAUDE.md Concurrency: a stage that drops an item shows the count to the user (A4)
- CLAUDE.md Data pipeline: a stage that drops an item hands on its result as missing (A4)
- CLAUDE.md Types: no string keys; a plain `Enum` here, as these keys index nothing (A5)
- `.claude/rules/docs.md`: a component is described in its own document (A6, A11)
- CLAUDE.md Settings: prefer a description for every field and panel shown to the user (A7)
- CLAUDE.md Packages: its files each hold one class or one subject, named after it (A8)
- `.claude/rules/perception.md`: a tensor read on another stream is marked there (A10)
- CLAUDE.md Plans and commits: a document describes what is built; what is not built is in the plan (A11)
