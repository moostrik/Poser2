# Poser2 plan

What is not built across the modules: the steps that came out of the architecture research of 2026-12-09 and its
analysis (deep-flow at 1b21cbe24, read on the PC). Every step is a proposal. **(seen)** is read in the code or in a
document of the repository, **(deduction)** is inferred, **(source)** is from a publication.

What the steps rest on: the structure is sound and stays (the stages, the broadcasts, the board, the render on its
own clock, one stamp per frame, the import layering). The app's latency from capture to swap is measured in the
timing report, and deep_flow's baseline at head is in `modules/flow/TIMING.md` (*The app at head*). The tables that
show a long render tick and a wait in the uploader are November's, made with the PC's pose model on the GPU; the
questions below hold them against the baseline.

## A. From the swap to the light

Owner: the measurement at the studio.

- **A1. From the swap to the light is not known.** `on_swap` reads the clock when `swap_buffers` returns
  **(seen)**; when that picture is on the screen depends on how Windows presents the window and on the display: a
  refresh or more **(deduction)**. To do, with Matthias at the studio: a slow-motion film (240 fps) of a hand and
  the main window together, the camera's image in one viewport and the fluid in another. The film's frames from the
  hand's start to its image's start are the latency from camera to screen, to within 4 ms; less the panel's
  `Render latency` of that moment, the time from swap to light. The frames to the fluid's start add the flow's own
  onset (the motion needs two captures, then the bridge's filters) **(deduction)**.

## Questions

1. **The render's tick.** In November deep_flow's `Render update` was 9.0 to 9.8 ms at the mean and 23 to 28 ms at
   p95, low_flow's 4.7 and 8.4 (`modules/perception/TIMING.md`); in the flow's own table the long tick comes with
   the particles or the bandpass on and not in the grid-only runs (9 to 10 ms at p95) **(seen)**. With v-sync a
   tick over 16.7 ms puts its picture on screen a refresh later **(deduction)**. Today the models run on the camera
   and the particles are off **(seen)**. If the baseline still shows a p95 over the refresh: a timer per part of
   the tick (the update callbacks, the perception frames' stages, the fluid, the monitors, the hold, the draw, the
   swap), read at p95 and p99; whether the long ticks are the GPU's queue or another thread holding the GIL decides
   the fix.
2. **The uploader.** In November the color's upload itself (`GPU Image Upload`) took 3 ms at the mean and 17 to
   18 ms at p95 in deep_flow, against 0.7 and 1.7 in low_flow, and a frame waited 2.3 to 2.9 ms at the mean and 12
   to 13 at p95 in the queue behind it (`modules/flow/TIMING.md`, `modules/perception/TIMING.md`) **(seen)**. The
   frame goes to the board when its depth is in, so a depth behind a stalled upload holds the frame
   **(deduction)**. The depth's own upload has no timer **(seen)**. If the baseline still shows the tail: a timer
   for the depth's upload and `Wait upload` per kind, then the cause of the stall in the upload call; the GPU busy
   with the fluid's step is the first suspect **(deduction)**.
3. **The depth's size.** The frame waits for its depth. Neural Depth at 384 × 240 arrives after 31 to 41 ms, at
   480 × 300 (today's) after 42 to 44 (`OAK4.md`, *Depth methods*): up to 10 ms sooner, for a coarser depth. To
   be judged on screen with the baseline's numbers. A frame with an older depth beside a newer color is not an
   option: its parts would be of two moments.
4. **The display's rate.** The camera runs at 50 fps (the mains), the display at 60 Hz: one tick in six has no new
   capture, and a capture waits 8 ms at the mean for its tick **(deduction)**. Does the installation's display
   take a variable rate (G-Sync)? Then the camera paces the tick: no wait and no uneven ticks. A fixed 50 Hz takes
   the uneven ticks away but leaves the wait drifting between 0 and 20 ms as the two clocks drift; 120 Hz halves
   the wait only when the tick fits in 8.3 ms, which it does not at today's sizes.

## Rules it touches

- Prefer the design with the lower latency, measured in the context of the app: A1.
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names: A1.
