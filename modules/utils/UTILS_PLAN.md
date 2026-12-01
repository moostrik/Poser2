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

## E. The pinned bar

Worked out with Matthias, 2026-12-01 and 02; no go yet. The goal: the app's health at a glance, and no warning of what does not
matter. The bar becomes one row: the lights `Camera`, `Drops` and `Output`, one latency number for each way to the show, and each
app's own controls and show readouts. Amber: something is off, the show goes on. Red: it does not. Grey: it can't judge yet.

| Light    | Shows                   | Amber                                               | Red                                        |
|----------|-------------------------|-----------------------------------------------------|--------------------------------------------|
| `Camera` | the slowest average fps | it is more than 5 % off; the mount                  | no frame for 1 s                           |
| `Drops`  | lost in the last 10 s   | 1 or more                                           | something lost in each of the last 10 s    |
| `Output` | the average fps         | the 1% low under three quarters of the target       | the 5% low under it                      |

| App         | `Output`'s target | Latencies in the bar, the average of 10 s, from the capture      |
|-------------|-------------------|------------------------------------------------------------------|
| deep_flow   | the loop's        | `RGB-D` to the swap that first shows it, `Poses` to ready        |
| low_flow    | the loop's        | `Segmentations` to the swap, `Poses` to ready                    |
| hd_trio     | none: grey        | `Segmentations` to the swap, `Poses` to ready                    |
| white_space | its light's, 32   | `Poses` to ready                                                 |
| smile       | the loop's        | `Image` to the swap; no `Camera` light                           |

The loop's target is what paces it **(seen: `WindowManager._write_rate`)**: the screen's refresh with v-sync, else `fps_limit`, else none.
So a 120 Hz screen is green where the app makes 120 and red where it does not, and 60 by `fps_limit` is judged against 60.

`Poses` is ready at the pose pipeline's last frame stage, before the prediction and the interpolation, which bridge this delay.
`RGB-D` is the image with the depth of its capture on its view; `Depth` stays the camera's depth as it arrives.

Output's numbers **(seen)**, the 13 timing logs at 60 Hz since 2026-11-21, each 25 s or more. With v-sync a missed refresh is shown for two,
so a low reads about 60 or 30: the 1% low falls at 1 miss in 100, the 5% low at 1 in 20 **(deduction)**; the average hides it. Not
checked: white_space's shares of 32, as no log holds its light's rate.

| App         | Runs | Average, median (lowest) | 5% low, median (lowest) | 1% low, median | 1% low under 45 |
|-------------|------|--------------------------|-------------------------|----------------|-----------------|
| deep_flow   | 8    | 59.6 (58.6)              | 57.9 (57.5)             | 50.3           | 3 runs          |
| low_flow    | 2    | 60.0 (60.0)              | 57.8 (57.2)             | 54.8           | 0               |
| white_space | 2    | 60.0 (60.0)              | 56.3 (55.3)             | 53.5           | 0               |
| smile       | 1    | 59.4                     | 59.1                    | 35.8           | 1 run           |

One commit a step, with its documents and tests. No app is run; Matthias looks at the bar himself.

- **E1. A light has three colors; `Perception` and `Input` go.** Problem **(seen)**: a status is a bool, green or red, and two badges judge
  by the 1% low of frames nobody sees late. To do: `Verdict` (`GREY`, `GREEN`, `AMBER`, `RED`, `IntEnum`) in `modules/utils`, which
  settings imports; `Widget.status` takes it in place of a bool, everywhere; the join's `perception` and the pose pipeline's
  `input` go, with their `fps` fields, which nothing else reads, and the shares into them. Check: `test_controls`, `test_widget`,
  `test_mirror`, the join's and the pipeline's tests, the settings files.
- **E2. Drops: the light and the terminal line only.** Problem **(seen)**: a loss shows in the light, in a row and in the stage's warning
  line, and the start of nearly every run lights it. To do: the light is grey until 10 s after the first picture (white_space:
  the first light frame), which `Render.on_swap` and the conductor tell the tally once; the verdict from the seconds of the last 10 with a loss. Gone:
  the row, `Pinned.DROPS`, `DropsReadout`, the three lists, the remembered fold, `PanelServer`'s `stages`, each app's
  `apps/<app>/stages.py` (not `apps/smile/render/stages.py`), `tests/test_stages.py`, `DropCount` and the totals. Check: `test_link`,
  `test_state`, the drop warning's tests, the guard tests. PANEL.md, UTILS.md.
- **E3. Camera: the rate and the mount.** Problem **(seen)**: the light judges the 1% low, and holds no value; nothing holds when the last
  frame came. To do: `CameraRates` gives the time since the last frame into the readings; the light is grey until 10 s after the app's
  start, then red without a frame, so a camera that never comes is red. The mount check stays in every app: in the flow apps it
  cannot fail, as the color OAK4's correction follows the IMU by the same 0.25°. `video_rate` and `video_low_fps` go; the log line stays.
  Check: `test_camera_health`, the camera's `test_settings`, `test_retry` (oak4), `test_control` (vimba), `test_camera` (webcam). CAMERA.md.
- **E4. Output: smooth at its target.** Problem **(seen)**: the average hides a missed refresh. To do: `FPS.get_rate_low(now, share)` for the 5%; `output_verdict` in `utils/time/fps.py`; the loop's target
  stays; grey for 10 s from its first swap and without a target, the conductor from its first light frame;
  `on_target`, `LOW_SHARE` and every `low_fps` field go. Check: `test_fps`, `test_window_manager`, the conductor's tests. WINDOW.md,
  FLOW.md, SETTINGS.md.
- **E5. The latencies: the numbers in the bar, one average a step in the groups.** Problem **(seen)**: 20 fields, a 99th percentile beside
  six, four of the last frame alone, and a folded row. To do: `Render`'s latency and the pose pipeline's, pinned `MAIN`, named as in the
  table in each app's settings; the flow apps' pose pipeline group is pinned again. Gone: `Pinned.LATENCY`, the row and its fold, every
  `latency_p99`, `get_percentile_99`, the join's `pose_set_latency`, `depth_latency`, `pose_latency`, `mask_latency`, `crop_latency`, and
  low_flow's `_PerceptionFrameJoinSettings`: the join's readout is `Perception frames`. Check: a test of each app's pinned fields, the
  settings files, `oak4_probe.py` imports. PANEL.md, PERCEPTION.md, smile's README where it names a readout.

## Open

- The Drops row's chain order: each app's `stages.py` list and `tests/test_stages.py` exist only to sort the chips in pipeline order; sorting by name or first drop would remove both. Parked (Matthias, 2026-12-01).

## Rules topic E touches

- CLAUDE.md Composition and wiring: "Fix a problem where it is made, not where it shows" (E2, E3, E4: each light waits for its own first item)
- CLAUDE.md Settings: "Prefer a description for every field and panel shown to the user" (E5)
- CLAUDE.md Types: "Prefer `IntEnum` over string keys for dict lookups and identifiers" (E1)
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones" (E1 to E5)
- CLAUDE.md API evolution: "Keep settings files in sync with code changes" (E1 to E5)
- CLAUDE.md Plans and commits: "A plan step that is checked by a run or a test is one commit" (E1 to E5)
- UTILS.md: utils imports nothing else of the project (E1)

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
