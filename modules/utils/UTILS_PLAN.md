# Utils plan

Proposed by the readouts thread, 2026-11-30 (deep-flow at f25aa60e); go 2026-11-30. **(seen)** is read in the code,
**(deduction)** is inferred. The topic spans the apps, but its tools, `FPS`, the latency record and `DropWarning`, are
utils'.

## A. Readouts: rates, pinned bar, drops

Known break left out: hd_trio's pose takes the render rate by binding `windows.avg_fps` (`main.py:199`), against
"Settings connect the user and a component, not two components"; it goes with hd_trio's rebuild.

## C. Drops in one place, the cameras' monitor

Written 2026-12-01 at 97286852. Decided with Matthias: no drop fields on the components; a pinned row `Drops`, its
totals counted from the start of the run; the verdict in the `Camera` badge, its three verdicts (`mount`, `camera_fps`,
`video_rate`) beside it, and the numbers in each camera's readings; one latency chip per camera; playback fills the
camera's readings group; pinned values stay in their groups too; one name, `dropped`, for a drop count that stays.

The survey's counts, 113 fields and 12 groups with nothing else, are not counted again here.

## D. Segmentation and Poses chips

Written 2026-12-01. Decided with Matthias: in the latency row, a `Segmentation` chip and a `Poses` chip beside each other,
each the time from the capture to its result's hand-on, whoever makes it; the display waits for neither.

- **D1. The two chips.** Matthias: "do the new chips". Problem **(seen)**: the one perception chip, `Perception frames`, times
  the join, in low_flow with the mask and in deep_flow with the depth. The mask's `mask_latency` holds one frame's value; the
  poses' latency is pinned nowhere in the flow apps, where the pose pipeline's own chip, of a later stage, is unpinned. To do:
  - `Segmentation`: average and 99th percentile, the worst camera's, recorded by the `Segmenter` as it hands a batch with a
    mask on, on its thread; in its settings, unpinned in hd_trio.
  - `Poses`: the same of each pose set with points, recorded by the join's `submit_pose_set`, a `PoseSetCallback`, on the
    producer's thread, with no queue. First in the join's settings, so it stands next to `Segmentation`; low_flow and deep_flow.
  - `Perception frames` stays.
  - Documents: PERCEPTION.md, PANEL.md.

  Check: unit tests of both (average, 99th percentile; nobody, or no mask or points, adds none; no frame waits for a pose set);
  each app's settings files load; pyright.
- **D2. The runs, on his go.** `-sim`, about 1 minute each: low_flow on `20261201-210819_LowMeasure`, `CAMERA` and `PC`;
  deep_flow on its saved recording. Check: `Poses` about the recorded latency where the poses are recorded, `Segmentation`
  beside it in low_flow, no stage drops more.

## Open

- The Drops row's chain order: each app's `stages.py` list and `tests/test_stages.py` exist only to sort the chips in pipeline order; sorting by name or first drop would remove both. Parked (Matthias, 2026-12-01).

## Rules topic C touches

- CLAUDE.md Concurrency: "A stage that drops an item shows the count to the user" (C1, C2, C3, C4)
- CLAUDE.md Naming: "Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change" (C4)
- CLAUDE.md Settings: "Prefer a description for every field and panel shown to the user" (C3)
- CLAUDE.md Settings: "Components take their settings object (or a `Group` of it) in the constructor, never as a global" (C4)
- CLAUDE.md Types: "Prefer `IntEnum` over string keys for dict lookups and identifiers" (C3)
- CLAUDE.md Time: "Read `time.perf_counter()` for every stamp and duration; `time.time()` and `monotonic()` step 15.6 ms on Windows, coarser than a frame" (C1)
- CLAUDE.md Composition and wiring: "Fix a problem where it is made, not where it shows" (C2)
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones" (C4, C5)
- CLAUDE.md API evolution: "Keep settings files in sync with code changes" (C4, C6)
- CLAUDE.md Plans and commits: "A plan step that is checked by a run or a test is one commit" (C1 to C7)
- CLAUDE.md Packages: "Inside a package, code that does the same is written once" (C6)
- camera.md: "The same setting has the same name on every camera" (C6)
- camera.md: "`oak_device/` holds only code that reads the same on depthai 2 and depthai 3" (C6)
- panels.md: "A component's monitors come last in its settings" (C6)
- docs.md: "State each fact in one place; elsewhere, link to that section instead of restating it" (C1 to C6)

## Rules topic D touches

- CLAUDE.md Data pipeline: "A stage treats a missing value the same whatever its cause" (D1)
- CLAUDE.md Time: "Read `time.perf_counter()` for every stamp and duration; `time.time()` and `monotonic()` step 15.6 ms on Windows, coarser than a frame" (D1)
- CLAUDE.md Performance: "Prefer the design with the lower latency, measured in the context of the app" (D1: no frame waits for the poses)
- CLAUDE.md Settings: "Keep `Field` descriptions to one short line of panel text: what the value is and its unit" (D1)
- CLAUDE.md Composition and wiring: "Fix a problem where it is made, not where it shows" (D1)
- CLAUDE.md Running code: "Run a test of the app or a GPU harness only on the user's go, and only what the plan names" (D2)
- CLAUDE.md Plans and commits: "A plan step that is checked by a run or a test is one commit" (D1)
- panels.md: "A component's monitors come last in its settings" (D1)
- docs.md: "State each fact in one place; elsewhere, link to that section instead of restating it" (D1)

## Rules it touches

- CLAUDE.md Concurrency: "A part that drops an item shows the count to the user" (A4, A8, A9)
- CLAUDE.md Time: "Downstream of the camera, take time from the frame or the tick instead of reading a clock" (A1, A6)
- CLAUDE.md Settings: "Keep `Field` descriptions to one short line of panel text: what the value is and its unit" (A2, A6)
- CLAUDE.md Settings: "Settings connect the user and a component, not two components" (A7; the hd_trio bind above)
- CLAUDE.md Naming: "Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change" (A2)
- CLAUDE.md Types: "Prefer `IntEnum` over string keys for dict lookups and identifiers" (A3)
- CLAUDE.md API evolution: "Keep settings files in sync with code changes" (A7)
- panels.md: "A component's monitors come last in its settings" (A7)
