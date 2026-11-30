# Utils plan

Proposed by the readouts thread, 2026-11-30 (deep-flow at f25aa60e); go 2026-11-30. **(seen)** is read in the code,
**(deduction)** is inferred. The topic spans the apps, but its tools, `FPS`, the latency record and `DropWarning`, are
utils'.

## A. Readouts: rates, pinned bar, drops

A1. One rate record. Today `utils.FPS` keeps 2 s of stamps and its minimum is one over the single worst gap, so one
hiccup swings it; when a stream stops, its last average and minimum stay on the panel **(seen**, `fps.py`**)**.
`FPS` keeps 10 s of frame gaps (600 at 60 fps) and gives two readings, both taken at a given `now`: the average, and
the 1% low, the rate at the 99th percentile gap, as RTSS and CapFrameX give it. The open gap since the last frame
counts, so a stopped stream falls to 0. The minimum, the maximum and the unused `get_count_processed`,
`get_count_dropped`, `dropped()` go. Check: `test_fps` on made-up stamps (steady, one hiccup, stopped).

A2. Each stream's rate is one chip, `<Stream> <average>/<1% low>`, e.g. `Render 60/58`, no unit on the chip; its
description gives the two numbers and the unit. Today every minimum is a chip of its own and all chips look alike, so a
stream's two chips can't be told from the next stream's **(seen)**. Renamed to the low: window `min_fps` → `low_fps`,
camera readings `video_min_fps` → `video_low_fps`, CameraHealth `video_min_fps` → `video_low_fps`, the light Clock's
`min_fps` → `low_fps`. A panel hint on the low field joins it into its average's chip after a `/` (`PinnedReadout`,
`controls.py:1194`; the hint goes into the mirror's `_HINTS`). Rates and latencies show as whole numbers.
CameraHealth's `video_rate` badge judges the low (same factor, half of `fps`). The Clock drops its own 1 s buckets
for `FPS`. Check: `test_camera_health`, `test_window_manager`, white_space `test_clock`.

A3. Two pinned rows. Today `pinned` is one flag, so every readout anyone pinned lands in one long row **(seen)**.
`pinned` becomes an IntEnum in `modules/settings`, `Pinned.MAIN` or `Pinned.LATENCY` (off by default). The panel draws
MAIN in today's row and LATENCY in a second row under it, "Latency", folded by default (`ui.expansion`, as `card()`
does). The 53 `pinned=True` call sites move to `Pinned.MAIN` or off (A4): camera_health 8, window_settings 2,
group_sync_gate 1, low_flow 9, deep_flow 7, white_space 15, smile 6, hd_trio 5. Check: `test_mirror` with the enum.

A4. The main row: controls, status badges and three readouts, the same in every app. Today deep_flow alone pins about
15 read-only chips **(seen)**.
- Output: the rate of what the show puts out: Render in deep_flow, low_flow, hd_trio and smile; in white_space the
  conductor's light frames (`conductor.py:192`), not the Clock, whose ticks count even when one fails to make a frame
  **(seen)**.
  Its target: the display's refresh rate under v-sync, which the window keeps from the video mode `monitor.py:48`
  already fetches (today it drops it **(seen)**), else `fps_limit`; the light's `light_rate`. With no target (v-sync
  off and `fps_limit` 0, debug only) the chip stays uncolored.
- Input: the rate at which the data pipeline hands its result to the output: Inference frames in deep_flow and
  low_flow; in white_space and hd_trio a new `FPS` on the pose pipeline's frames where `PosePipeline` hands them on;
  none in smile.
  Its target: `input_fps` (INIT), shared into the join's and the pose pipeline's settings as the pose group's
  `frequency` already is; poses judge against `input_fps / interval` (the crop `interval`). Today neither is given a
  rate **(seen)**.
- Output and Input are status badges with their value: green while the average is within 5% of the target and the
  1% low at least 90% of it, red otherwise; at 60 Hz with v-sync one missed frame is a 30 fps gap, so 90% means fewer
  than 1 in 100 frames missed. The status badge (`controls.py:269`, bool only, redraws only on its own value
  **(seen)**) keeps the bool as the verdict, names its value field(s) with the existing `options` hint, redraws when
  they change and reserves its width.
- Drops: the items all stages dropped over the last 10 s, as a status badge with the count: `Drops 0` green,
  `Drops 12` red, the same status badge with a value.
  `DropWarning` keeps one process-wide tally, filled when it logs its warning (up to 1 s late, no extra clock), like
  `PerformanceTimer`'s registry; the log names the stage. Check: `test_drop_warning` for the tally.

A5. One camera badge. Today CameraHealth pins three badges, `mount`, `camera_fps` and `video_rate`; deep_flow and
low_flow hide `mount` with an override of their own **(seen)**. They become one status badge, `Camera`: OK when every
camera's rate is within 5% of `fps`, its 1% low at least half of `fps`, and its measured tilt and roll within 0.25° of
what its image is corrected for; a camera without a reading or a correction is skipped, as today (NaN) **(seen)**.
When it turns red, one log line names the camera and the failed check. The three verdicts stay as monitors in
CameraHealth's group. deep_flow's and low_flow's hidden `mount` goes once the build has read why it was hidden.
Check: `test_camera_health`.

A6. The latency row: each step's latency since capture, average/99th percentile in ms (`Poses 38/45`), in the order
the chain runs; the last chip is the end-to-end latency, the gap between two chips that step's own time. Today
latencies are measured in a few places, each its own way (smoothed, last frame only, or drawn series) **(seen)**. A
`utils` latency record kept like `FPS` (10 s) takes `now - timestamp` at each hand-on:
- Video (arrival on the PC) and Depth in deep_flow, the worst camera;
- Poses on the pose pipeline's frame stages (their frames carry the capture; the output frames carry the tick), or
  Inference frames in deep_flow and low_flow;
- Motion in deep_flow and low_flow;
- Render, recorded by the app's render after the swap, once per new image, from the newest inference frame it drew;
  the window manager knows no capture time **(seen)**.
Bridge and fluid get no chip: they run on the same image in the same tick, so they are inside Render's. In -sim the
chips count from playback. deep_flow's and low_flow's drawn series take their samples from these records instead of
measuring a second time. `Link`, `Clock overruns` and the old latency fields leave the bar. Check: a test of the
record next to `test_fps`; low_flow `test_pose_rate`, `test_inference_frames` follow.

A7. The cadence group goes; each rate lives with the component that counts it. Today four apps copy counters from
other components into `setup.cadence` on the render tick (`_update_cadence`, `_update_drops`) **(seen)**. Inference
frames move into `InferenceFrameJoin`'s monitors, Motion into the motion render stage's settings, Poses into
`PosePipeline`'s monitors, each last in its group (panels.md). `CadenceSettings`, both update callbacks and the empty
`"cadence": {}` in deep_flow's and low_flow's studio.json go; `scripts/cadence_probe.py` follows the new paths.

A8. Each stage that drops has its own `dropped` monitor. Today the summed counts hide which stage dropped and miss
some (segmentation is in no sum; smile's uploader count shows nowhere) **(seen)**. The sums go with A7;
`SerialUploader`, `BatchUploader`, `CameraSync` (frames and tracklets) and `PosePipeline` get a `dropped` field.

A9. The drops that are counted but never logged get a `DropWarning`, so the Drops badge sees them: the board's
inference frames, the recorder's queue-full drops (`recorder.py:508, 516`), the screen recorder's drops and Vimba's
`dropped_frames` **(seen)**.

A10. Docs follow: UTILS.md (the tally), SETTINGS.md (`pinned`), PANEL.md (the bar's two rows), CAMERA.md (cameras'
health), OAK4.md:30-34, INPUT_THREADS.md:109-112, HD_TRIO.md:20, INFERENCE.md:99, WINDOW.md:16, FLOW.md:299,
RENDER.md:43, white_space CALIBRATION.md:36/690/697, smile README.md:150, the comment at launcher.py:44.

Check for the topic: the tests named above and the full suite; each app runs once in -sim (deep_flow, low_flow,
white_space, hd_trio, smile) and both rows are read by eye.

Known break left out: hd_trio's pose takes the render rate by binding `windows.avg_fps` (`main.py:199`), against
"Settings connect the user and a component, not two components"; it goes with hd_trio's rebuild.

## Rules it touches

- CLAUDE.md Concurrency: "A part that drops an item shows the count to the user" (A4, A8, A9)
- CLAUDE.md Time: "Downstream of the camera, take time from the frame or the tick instead of reading a clock" (A1, A6)
- CLAUDE.md Settings: "Keep `Field` descriptions to one short line of panel text: what the value is and its unit" (A2, A6)
- CLAUDE.md Settings: "Settings connect the user and a component, not two components" (A7; the hd_trio bind above)
- CLAUDE.md Naming: "Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change" (A2)
- CLAUDE.md Types: "Prefer `IntEnum` over string keys for dict lookups and identifiers" (A3)
- CLAUDE.md API evolution: "Keep settings files in sync with code changes" (A7)
- panels.md: "A component's monitors come last in its settings" (A7)
