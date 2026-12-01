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

CAMERA_PLAN topic A is built (da7e2a03..6a3fde14): the tracker's settings are `enter` and `stay`, the flow apps'
inference settings sit at `setup.inference`, the render's `camera` stage is `input`. C4 empties groups in that layout; no step
here names a tracker setting.

- **C5. `CameraHealth` keeps the badge, its verdicts and its log line.** Built after C6, which makes the class it pins
  in. Problem **(seen)**: it copies seven numbers out of the readings (`video_fps_avg`, `video_low_fps`,
  `video_latency`, `video_latency_p99`, `depth_latency`, `depth_latency_p99`, `link`), so each is on the panel twice
  and the copy is of the worst camera without saying which. To do:
  - The seven go; `camera`, `mount`, `camera_fps` and `video_rate` stay; `update` judges from the readings. deep_flow's
    own `_CameraHealthSettings`, which only pins `depth_latency`, goes.
  - The Latency row's `Video` and `Depth` are one chip per camera, average / 99th percentile from each camera's
    readings. They are pinned in the rig camera's classes only, `RigCameraReadings` (`Video`) and `DepthReadings`
    (`Depth`, deep_flow's alone), each p99 `joined`; smile's `oak4` and `replay` groups are not pinned (`Group`'s
    `pinned=False`).
  - The panel control adds the camera id, from the `cam_<id>` group, to the label where the app has more than one
    camera: "Video 0 12/18 ms". A chip in ms shows whole ms.

  Check: `test_camera_health`: badge, verdicts and log line as today; `test_controls`: the id with several cameras and
  without with one, whole ms.
- **C7. The whole.** Problem: the rows and the runs are only seen in an app. To do:
  - Each app `-sim` once, at the end, both new rows read by eye: deep_flow, low_flow, hd_trio, white_space, smile,
    about 1 minute each.
  - deep_flow live on the OAK4, about 1 minute: the camera's own drops reach the row as `Camera 0`.
  - deep_flow `-sim` about 1 minute, made to fall behind for 10 s by an uncommitted sleep in one stage's job: its chip
    is seen red, and no longer red 10 s after, its total kept.
  - The full suite in both venvs, and pyright.

  Check: each app's rows as C3 and C5 say; no test fails.

Documents, with the step that changes what they state: UTILS.md (the tally, the Stage's count; a stopped stage gets a
chip but no log line), PANEL.md (the third row, `Drops`; the chips' camera id), SETTINGS.md (`Pinned`), CAMERA.md
(health, readings, `roll_offset`), OAK4.md, INFERENCE.md, INPUT_THREADS.md, RECORDING.md, VIDEO.md, POSE.md and
SCREEN_RECORDING.md where they name a count; HD_TRIO.md, LOW_FLOW.md's and OAK4.md's measured tables keep their rows;
smile's SMILE.md and its README.md lines for `dropped_frames`; white_space's CALIBRATION.md (the `roll_offset` path,
`camera_health`).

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

## Rules it touches

- CLAUDE.md Concurrency: "A part that drops an item shows the count to the user" (A4, A8, A9)
- CLAUDE.md Time: "Downstream of the camera, take time from the frame or the tick instead of reading a clock" (A1, A6)
- CLAUDE.md Settings: "Keep `Field` descriptions to one short line of panel text: what the value is and its unit" (A2, A6)
- CLAUDE.md Settings: "Settings connect the user and a component, not two components" (A7; the hd_trio bind above)
- CLAUDE.md Naming: "Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change" (A2)
- CLAUDE.md Types: "Prefer `IntEnum` over string keys for dict lookups and identifiers" (A3)
- CLAUDE.md API evolution: "Keep settings files in sync with code changes" (A7)
- panels.md: "A component's monitors come last in its settings" (A7)
