# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## C. The interval is the PC model's

Written 2026-12-01; waits for Matthias' go. Decided with Matthias: an interval is only for a model on the PC,
where the camera's rate is above what it can do; the camera poses every frame. Its default is 1; of the settings files,
only low_flow's sets the pose's to 2, for the PC's poses.

- **C4. The runs, on his go.** `-sim`, about 1 minute each: low_flow's one setup file with `pose_producer` `PC` (poses
  every other frame) on `20261130-170446_LowMeasure`, and `CAMERA` (recorded) on a LowMeasure recorded again through the
  OAK4 first, as that one has no poses on every other frame **(seen: 867 of its frames)**; white_space and hd_trio once. Check: the
  perception rate and `Perception frames` as before, the `input` badge of white_space and hd_trio green as before, no
  stage drops more. Owed: low_flow's camera route live, with a player.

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

- `CLAUDE.md` Running code: "Run a test of the app or a GPU harness only on the user's go, and only what the plan names" (C4)
- CLAUDE.md Plans and commits: "A plan step that is checked by a run or a test is one commit" (C4)
