# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## C. The interval is the PC model's

- **C5. One group `pc` in white_space and hd_trio.** Matthias' go, 2026-12-01. Problem **(seen)**: C3 made two groups of what
  only the PC reads, `camera.pc_person_detector` and `pose.pc_pose`, and the models' runtime and files and hd_trio's mask sit
  apart from them. To do: one group `setup.pc`, as low_flow's `perception.pc`: `model_type`, the paths, `verbose`, then
  `person_detector`, `pose`, and in hd_trio `segmentation_crop` and `segmentation`, with the pose's and the mask's shared
  `interval` and `offset`. Before `pose` in `setup`, as the two models are in different groups there. Both `main.py`, the four
  settings files (values unchanged), `model_benchmark.py`, `white_space_probe.py`, PERCEPTION.md, RECORDING.md, TRACKER.md,
  HD_TRIO.md.

  Check: every setting of each file loaded before and after, the same at its new path; both apps' tests, perception's, the
  guard tests, an import of both mains, pyright. No run.

## Owed

- low_flow's camera route live on the OAK4, with a player.
- deep_flow's replay: its poses' way is new, and the plan's runs had none of it.

## Open points

- The models' GPU order. Every model worker runs on a plain `torch.cuda.Stream()`, so the pose model, the segmenter
  and YOLO share the default CUDA stream priority **(seen: `ModelWorker._prepare`)**; ONNX Runtime and TensorRT run
  their kernels on that stream (`user_compute_stream`, `execute_async_v3`) **(seen)**. Today the order is the CPU's
  submission order only: the crop models first, YOLO last. Where an app alternates the two on the PC, the pose on one
  frame and YOLO on the next ([PERCEPTION.md](PERCEPTION.md#the-perception-stage)), they meet on the GPU only when one runs late. A per-worker `torch.cuda.Stream(priority=…)` would make
  the GPU order follow each app's model order **(deduction, untested)**. The priority follows the order the app
  already lists its models in, the first highest and YOLO last, with no new setting (Matthias, 2026-11-25). A GPU has
  only a few stream priority levels, often two, so two models may share one; check the card's range
  (`torch.cuda` / `cudaDeviceGetStreamPriorityRange`) first **(deduction)**. A fixed order, the models one after
  another, was weighed and not chosen: it loses the overlap on a GPU the pose model doesn't fill, and the next
  image's pose still waits behind a running YOLO **(deduction)**. It is a speed-up: baseline / change / baseline,
  and Matthias's decision.

## The rules it touches

- panels.md: "A settings class mirrors the code it configures: a group for each step, in the order the code runs them" (C5)
- `CLAUDE.md` API evolution: "Keep settings files in sync with code changes" (C5)
- `CLAUDE.md` API evolution: "Update all affected call sites in the same change" (C5)
