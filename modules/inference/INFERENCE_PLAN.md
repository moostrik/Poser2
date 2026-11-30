# The inference package's plan

What is not built in `modules/inference`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [INFERENCE.md](INFERENCE.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## A. Names

- A1. `StagingRing` (`preprocessing/staging_ring.py`) is renamed after what it is, a pool of staging buffers taken
  in turn (triple buffering), not a ring buffer; the name is decided at its go, and its module, `ImageUpload`'s use
  (`preprocessing/image_upload.py`) and INFERENCE.md change with it. Why: it holds `STAGING_COUNT` separate pinned
  buffers per key, takes the next with `slot = (slot + 1) % STAGING_COUNT` and waits for that buffer's copy event
  (`StagingRing.buffer`); a ring buffer is one block with a wrapping head **(seen)**. Check: the inference unit
  tests, an import of each app's main.

## C. Alternate the models: person on one frame, pose on the next

Goal: lower latency for the whole deep_flow app, camera image to fluid on screen. Today at 50 fps the person detector
runs on every set and the pose on every other one (`pose_crop.interval` 2), so every second frame has both models on
the GPU beside the GL fluid **(seen**: `Inference._run`, `inference.py:173-176`, submits the detector for every set;
tonight's run: detector 8.4 ms, pose 10.1 ms, render interval p99 32.7 ms**)**. The pose waits behind the fluid, and
CUDA stream priority can't reorder that (research thread). A pose crop uses the box of the frame before it, so a
detector on odd frames and a pose on even ones keeps the pose's box as fresh as today **(seen**: `_run` copies the
tracker's last boxes before it submits this set's detection**)**.

C1. The detector gets a schedule. Today it has none, and the crop counts its own sets (`CropExtractor._processed`,
`crop_extractor.py:66, 169-178`, one count for all cameras, never reset) **(seen)**. `Inference._run` keeps the one
set count and passes it to the crop step and the detector: the crop keeps its `interval` (unchanged, so the OAK4's
on-camera crop, which reads the same settings, is untouched); `PersonDetectorSettings` gains `interval` and `offset`,
due when `(index + offset) % interval == 0`, default 1 and 0 so every app runs as today. A skipped run submits
nothing to the detector: the tracker gets no message, never an empty detection, which SORT would count as a miss
**(seen**: `sort_tracker.py:9-10`, `person_detector.py:49-51`**)**. Check: a test of the schedule (intervals 1 and 2,
offsets 0 and 1: which sets run each step, and that a skipped set sends the tracker nothing).

C2. deep_flow alternates: detector interval 2 offset 1, the crop's interval 2, in its settings files. A track's `age`
counts detector runs, so `age_filter` 3 now waits 3 runs of 40 ms, pick-up 60 → 120 ms **(deduction)**; `age_filter`
stays 3 and its description says "runs", not "frames". Recordings made this way hold tracklets on every other frame;
the recorder waits about one frame longer for them **(seen**, `recording_join.py:330-348`**)**. Check, once at the
end: deep_flow -sim on 20261130-170746_DeepMeasurement with `pose_producer` PC (with RECORDED the recording picks the
pose frames), baseline and change back to back, about 1 minute each, timings after 10 s: display latency (the
Latency row's Render chip, mean and p99), render interval (mean and p99), pose latency, and no player lost or
swapped; then play back a short recording made with the change and confirm its tracklets on every other frame are
read without a fault.

C3. Docs follow: INFERENCE.md 75-82 (the detector) and 155-166 (the schedule), TRACKER.md 84-85 (`age` counts runs);
INFERENCE_PLAN's open point on the models' GPU order notes this schedule.

## Open points

- The models' GPU order. Every model worker runs on a plain `torch.cuda.Stream()`, so the pose model, the segmenter
  and YOLO share the default CUDA stream priority **(seen: `ModelWorker._prepare`)**; ONNX Runtime and TensorRT run
  their kernels on that stream (`user_compute_stream`, `execute_async_v3`) **(seen)**. Today the order is the CPU's
  submission order only: the crop models first, YOLO last. A per-worker `torch.cuda.Stream(priority=…)` would make
  the GPU order follow each app's model order **(deduction, untested)**. The priority follows the order the app
  already lists its models in, the first highest and YOLO last, with no new setting (Matthias, 2026-11-25). A GPU has
  only a few stream priority levels, often two, so two models may share one; check the card's range
  (`torch.cuda` / `cudaDeviceGetStreamPriorityRange`) first **(deduction)**. A fixed order, the models one after
  another, was weighed and not chosen: it loses the overlap on a GPU the pose model doesn't fill, and the next
  image's pose still waits behind a running YOLO **(deduction)**. It is a speed-up: baseline / change / baseline,
  and Matthias's decision.

## The rules it touches

- `CLAUDE.md` Naming: name a concept after what it is in the domain, and use that one term everywhere it appears
- `CLAUDE.md` Performance: prefer the design with the lower latency, measured in the context of the app
- `CLAUDE.md` Composition and wiring: pass collaborators and fixed structure (counts known at startup) through
  constructors; tunable values come from settings
- `CLAUDE.md` Data pipeline: only the tracker ends a player
- `CLAUDE.md` API evolution: keep settings files in sync with code changes
