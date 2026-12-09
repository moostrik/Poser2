# Poser2 plan

What is not built across the modules: the steps that came out of the architecture research of 2026-12-09 and its
analysis (deep-flow at 1b21cbe24, read on the PC; nothing was run). Every step is a proposal. **(seen)** is read in
the code or in a document of the repository, **(deduction)** is inferred, **(source)** is from a publication.

What the steps rest on: the structure is sound and stays (the stages, the broadcasts, the board, the render on its
own clock, one stamp per frame, the import layering). What is missing is a measurement of the latency the app is
judged by. The tables that show a long render tick and a wait in the uploader are November's, made with the PC's
pose model on the GPU; whether they hold today is for the baseline, so both are questions here, not steps.

## A. Latency, drops and intervals in the timing report

Owner: `modules/utils` (`Latency`, `DropWarning`, the timing session), `modules/camera` (`StreamMeter`) and the
scripts that read the report.

- **A1. The app's latency is in no report, and three mains measure the camera's interval themselves.** The time
  from an image's capture to its swap is added to a `Latency` in `Render.on_swap` and leaves it only as the panel's
  rounded average (`window.latency`); every stream's latency (video, depth, poses, perception frames) ends the same
  way in its `StreamMeter`, and the motion's in `MotionLayer` **(seen)**. A timing session keeps `PerformanceTimer`
  samples only (`PerformanceTimer.stop_session`) **(seen)**, so two runs cannot be compared on the first thing the
  app is judged by. And deep_flow, low_flow and hd_trio each hold `_on_image` and a `_last_camera_frame` dict, the
  same text, to turn the uploader's images into the `CAMERA_INTERVAL` series **(seen)**: a measurement and its state
  in the composition root, made after the uploader instead of at the camera. To do:
  - A `Latency` takes a name, and each latency it is given is also a sample of a `PerformanceTimer` of that name, so
    it is in the session's report and reaches the series as any timer does. The names follow `Render interval`:
    `Render latency` (capture to swap), `motion latency`, and a `StreamMeter`'s `<its name> latency`. The timer
    prints no line of its own in the terminal (`report=False`); the `Latency` keeps its own average over the last
    seconds for the panel, which is no value when no item came.
  - A `StreamMeter` also times the interval between its items' stamps, `<its name> interval`; a stream without a
    stamp (vimba's and the webcam's video) by its arrivals, which are its stamps **(seen)**.
  - The three mains lose `_on_image`, `_last_camera_frame` and their wiring; their `series.py` map `video interval`
    to `CAMERA_INTERVAL`.
  - With it: `modules/utils/tests/test_latency.py`, `modules/camera/tests/test_stream_meter.py`, UTILS.md.
- **A2. Drops are in no report.** A `DropWarning` holds its own total, and the class holds only the last 10 s
  (`TALLY_WINDOW`) **(seen)**; a report has no drops, and `timing_compare.py` passes a build that drops more. To
  do: `DropWarning.totals()`, every warning's total by its name; the session reads it at its start and at its end
  and writes the difference per stage as `drops` in the report; `timing_compare.py` prints them beside the timers
  and fails when a stage dropped more than in the baseline. With it: `test_drop_warning.py`.
- **A3. One run is compared with one run.** The tick's p95 moves between 26 and 40 ms from run to run on the same
  code (`modules/flow/INPUT_THREADS.md`, *Counted*) **(seen)**, and `timing_compare.py` takes one report a side, so
  its PASS or FAIL can be the run's luck. To do: `timing_compare.py` takes several reports a side and compares the
  medians of the runs' means and p95s, and of their drops; `trial_runs.py` gets `--repeat`, its runs taking turns
  (base, change, base, change). With it: the README's line on `timing_compare.py`.
- **A4. deep_flow has no timing at head.** The tables in `modules/flow/TIMING.md` and
  `modules/perception/TIMING.md` are from November, most of them from before detection and pose moved onto the
  camera **(seen)**. To do, after A1 to A3: three runs of `launcher.py -app deep_flow -sim -ni -timing 60 -warmup 10`
  on `20261203-114356_DeepMeasurement_v2`, about 5 minutes together; their medians as the baseline table in
  `modules/flow/TIMING.md`, with its date, commit, recording and settings. It shows the app's latency from capture
  to swap, its drops, and whether the tick and the uploader still have the tails the questions below describe.
- **A5. From the swap to the light is not known.** `on_swap` reads the clock when `swap_buffers` returns
  **(seen)**; when that picture is on the screen depends on how Windows presents the window and on the display: a
  refresh or more **(deduction)**. To do, with Matthias at the studio: a slow-motion film (240 fps) of a hand and
  the main window together, the camera's image in one viewport and the fluid in another. The film's frames from the
  hand's start to its image's start are the latency from camera to screen, to within 4 ms; less the panel's
  `Render latency` of that moment, the time from swap to light. The frames to the fluid's start add the flow's own
  onset (the motion needs two captures, then the bridge's filters) **(deduction)**.

## B. The CI and three stale lines

Owner: `.github/workflows/tests.yml` and the three documents.

- **B1. The CI's list is out of date.** `.github/workflows/tests.yml` names `modules` and `modules/face`, which
  have no `tests/`; it leaves out the root `tests/` and 31 more test folders (perception, recording,
  camera/geometry, gl, window, board, sequencer and low_flow among them); it runs on pull requests and on pushes
  to `main` only **(seen)**. To do: the first job finds the `tests/` folders itself, the root's included; a folder
  that cannot run on the runner (it needs a GPU, ffmpeg or a camera) is named in one skip list with its reason; the
  folders of the second job, which runs on depthai 2 (`apps/white_space`, `apps/hd_trio`, `modules/camera/oakd`),
  stay its named list and are skipped in the first; both run on pushes to `deep-flow` too.
- **B2. Three stale lines.** `modules/flow/INPUT_THREADS.md` lists a tracker thread for deep_flow, which has none
  (`apps/deep_flow/main.py`: "no tracker here"); `modules/tracker/TRACKER_PLAN.md` cites
  `../recording/replay/camera.py`, which is `modules/camera/replay/camera.py`, and calls perception "inference";
  `pyproject.toml`'s description names no Low Flow **(seen)**. To do: the three corrected.

## Questions

1. **The render's tick.** In November deep_flow's `Render update` was 9.0 to 9.8 ms at the mean and 23 to 28 ms at
   p95, low_flow's 4.7 and 8.4 (`modules/perception/TIMING.md`); in the flow's own table the long tick comes with
   the particles or the bandpass on and not in the grid-only runs (9 to 10 ms at p95) **(seen)**. With v-sync a
   tick over 16.7 ms puts its picture on screen a refresh later **(deduction)**. Today the models run on the camera
   and the particles are off **(seen)**. If A4 still shows a p95 over the refresh: a timer per part of the tick (the
   update callbacks, the perception frames' stages, the fluid, the monitors, the hold, the draw, the swap), read at
   p95 and p99; whether the long ticks are the GPU's queue or another thread holding the GIL decides the fix.
2. **A later start of the tick.** With v-sync the swap waits 8.65 ms at the mean for the refresh
   (`modules/window/WINDOW.md`, deep_flow -sim) **(seen)**; the next tick starts right after it, so what it reads
   from the board is that much older when its own picture goes out **(deduction)**. Worked out: the loop waits on
   its `Waker` after the swap and starts the tick a set time before the next refresh, a setting in ms with
   `enabled`; every frame's latency falls by that wait (Unreal's low-latency frame syncing **(source)**). The room
   is the swap's wait less the wake's lateness (0.98 ms at the mean, 5.2 at p99, measured in white_space, WINDOW.md)
   and less the tick's spread, which A4 gives. The loop does not hold the time of the next refresh today
   **(seen)**. Built when A4 shows room.
3. **The uploader.** In November the color's upload itself (`GPU Image Upload`) took 3 ms at the mean and 17 to
   18 ms at p95 in deep_flow, against 0.7 and 1.7 in low_flow, and a frame waited 2.3 to 2.9 ms at the mean and 12
   to 13 at p95 in the queue behind it (`modules/flow/TIMING.md`, `modules/perception/TIMING.md`) **(seen)**. The
   frame goes to the board when its depth is in, so a depth behind a stalled upload holds the frame
   **(deduction)**. The depth's own upload has no timer **(seen)**. If A4 still shows the tail: a timer for the
   depth's upload and `Wait upload` per kind, then the cause of the stall in the upload call; the GPU busy with
   the fluid's step is the first suspect **(deduction)**.
4. **The depth's size.** The frame waits for its depth. Neural Depth at 384 × 240 arrives after 31 to 41 ms, at
   480 × 300 (today's) after 42 to 44 (`OAK4.md`, *Depth methods*): up to 10 ms sooner, for a coarser depth. To
   be judged on screen once A4 has the numbers. A frame with an older depth beside a newer color is not an option:
   its parts would be of two moments.
5. **The display's rate.** The camera runs at 50 fps (the mains), the display at 60 Hz: one tick in six has no new
   capture, and a capture waits 8 ms at the mean for its tick **(deduction)**. Does the installation's display
   take a variable rate (G-Sync)? Then the camera paces the tick: no wait and no uneven ticks. A fixed 50 Hz takes
   the uneven ticks away but leaves the wait drifting between 0 and 20 ms as the two clocks drift; 120 Hz halves
   the wait only when the tick fits in 8.3 ms, which it does not at today's sizes.

## Rules it touches

- Prefer the design with the lower latency, measured in the context of the app: A1, A4, A5.
- A stage that drops an item shows the count to the user: A2.
- Fix a problem where it is made, not where it shows: A1 (the camera's interval, at the camera).
- `main.py` composes the app from reusable modules (app-lifecycle.md): A1.
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names: A4, A5.
- Compare a result only with rows of the same recording, settings and code paths (flow.md): A3, A4.
- A measured table names its kind, date, commit, recording and settings (flow.md): A4.
- A document describes what is built; what is not built is in the plan: B2.
