# Utils plan

Proposed by the readouts thread, 2026-11-30 (deep-flow at f25aa60e); go 2026-11-30. **(seen)** is read in the code,
**(deduction)** is inferred. The topic spans the apps, but its tools, `FPS`, the latency record and `DropWarning`, are
utils'.

## A. Readouts: rates, pinned bar, drops

Known break left out: hd_trio's pose takes the render rate by binding `windows.avg_fps` (`main.py:199`), against
"Settings connect the user and a component, not two components"; it goes with hd_trio's rebuild.

## B. Torch's CPU threads

Problem: torch's CPU thread pool (Intel OpenMP, 16 threads, never sized) spins. The uploader's per-frame host copies
(`staging.copy_(torch.from_numpy(...))`) wake it, and between frames 15 of its threads spin at about 99% each
**(seen)**: 1500% CPU from the copy alone, 15 threads in white_space.

- B1. `torch.set_num_threads(1)` once in `launcher.py`, beside its other process-wide torch setting. Torch does no CPU
  work that needs a pool; the models run on the GPU. The copy takes one core: 0.06 ms with 16 threads, at most 0.3 ms
  with one, measured on an idle core **(seen)**. Check: deep_flow -sim on `20261112-125832_measure_v2`, about 1 minute:
  process CPU and the render's timings against the run of 2026-11-30 (16.1 cores; render interval 17.60 / 33.7 ms p99,
  update 10.22).

## Rules it touches

- CLAUDE.md Concurrency: "A part that drops an item shows the count to the user" (A4, A8, A9)
- CLAUDE.md Time: "Downstream of the camera, take time from the frame or the tick instead of reading a clock" (A1, A6)
- CLAUDE.md Settings: "Keep `Field` descriptions to one short line of panel text: what the value is and its unit" (A2, A6)
- CLAUDE.md Settings: "Settings connect the user and a component, not two components" (A7; the hd_trio bind above)
- CLAUDE.md Naming: "Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change" (A2)
- CLAUDE.md Types: "Prefer `IntEnum` over string keys for dict lookups and identifiers" (A3)
- CLAUDE.md API evolution: "Keep settings files in sync with code changes" (A7)
- panels.md: "A component's monitors come last in its settings" (A7)
- CLAUDE.md Performance: "Prefer the design with the lower latency, measured in the context of the app" (B1)
