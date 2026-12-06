# low_flow's plan

A new app, `low_flow`: equal to deep_flow, on the 2D flow, with a higher-resolution solver. The same camera
(one OAK4, `.venv`), view, pose, monitors and panels; the 2D motion, bridge and fluid in place of the 3D's.
It is to the 2D flow what deep_flow is to the 3D, the place it is built and tried. The app comes first, without
the flow, so each 2D stage is tried in it as it is built. Both apps take the flow plan's `color` stage and the
bridge's `filters` group (its D8, D9, built).

The rule: the 2D and the 3D are separate implementations, each with its own kernels, textures and classes; the 2D's
kernels carry no z (RG velocities, no z positions), so they cost only what x/y costs. They share the contracts: the
stage layers' base, the inputs and outputs, the settings' shape and names, the Python both run around their
kernels (in an ABC, as a family of classes that share code), and kernels that hold no z already.

| Stage  | Shared                                                                                  | 2D: its own                                         | 3D: its own                                          |
|--------|-----------------------------------------------------------------------------------------|-----------------------------------------------------|------------------------------------------------------|
| view   | none: each app its own; the flow takes what `MotionInput` and `BridgeInput` hold        |                                                     |                                                      |
| motion | `MotionLayer`, its input and output; the x/y solve (`LucasKanadeFlow`, z-free)          | `LucasKanadeFlow2D`: compose, mask, guard, RG       | `LucasKanadeFlow3D`: z, z position, `smooth_like_z`  |
| bridge | `BridgeLayer`, its input and output; the ABC `Bridge` with the readings' mixing, the ports, the sizes; the settings; `FrameMax`, `decay_weight`, the blur's weights | `Bridge2D`: lowpass, bandpass, mix, peak kernels, RG, no z positions | `Bridge3D`: its kernels as they are |
| fluid  | `FluidLayer`, its input and what each injection means; the panel's groups and names; `TimeStep`; the blend and LUT | `Fluid2D` and its injection kernels | `Fluid3D`, the march |

What goes, from `modules` only (hd_trio's copies stay): the 2D fluid's density channel per injection,
`DensityColorize` and `Injection.tint`.

Latency is the first measure in both apps. The camera stays at 50 fps (the 50 Hz mains in Europe): the boxes and the
segmentation keep up with it (20 ms a frame), the pose at its interval (25 fps), the render with the flow at HD
aims at 60 fps (16.7 ms); falling short is no blocker for now; the perception moves to the camera later, out of this plan (its option, `device` `CAMERA`). A step adds no frame of delay: the motion and the bridge run once per
capture, the fluid once per tick, as in deep_flow. deep_flow's kernels are not changed by any step.

The 2D fluid's grid is HD by default: 1080 × 1920 (9:16), half the output's 4K, so each cell holds 2 × 2 of the density's pixels; about 18 times the
3D's 256 × 448 cells per layer. Its density is at the output's 2160 × 3840, carried by the grid's velocity, as
`Fluid2D` already holds it (its density at the output's size, apart from the grid's). The grid is set larger or smaller by the times after each fluid step; the multigrid pressure (D3) is what
keeps it fast, its coarse levels rounded up where a side halves to an odd size (1080 to 135 after three).

hd_trio moves onto this 2D flow later, in a plan of its own, so the 2D stays built for it: several cameras, an
injection per camera with its weight (the player's motion, the similarity) and its own color (the track
color), one fluid per screen. Until then hd_trio runs its own copy, unchanged.


## A. low_flow's loose ends

- **A1.** The show stays empty in -sim on the camera route: a replay makes no camera pipeline, so no masks come
  (`CameraPerception.join_results` is empty while replaying), the view's mask is cleared, and the motion and the
  bridge, gated by it, put nothing into the fluid (the code). A recording holds no masks: its tracks are the ones
  their producers declare (`TrackHeader`, RECORDING.md), and low_flow's camera pipeline declares none for its masks.
  It declares its masks (`CameraMasks`: a frame's slot image and its slots) with a `TrackHeader`
  each, both following the capture: a picture, gray, lossy, its slot levels spread over the gray range so they come
  back from lossy coding (rounded to the nearest on reading); and a line of each frame's slots. They are declared only where the pipeline sends them, on the camera route, not the
  PC route, where they would only be counted and warned of as silent tracks; lossy because low_flow's recorder is on
  the iGPU, where exact fidelity is refused. Its `TrackCodec` turns a `CameraMasks` into the two and back, on the
  writer's and the reader's threads. In a replay low_flow makes a `TrackReplay` with that codec per camera, as it does
  for the poses, and wires its callback to the same handler as the live pipeline's masks callback, so the masks reach
  the perception frame join as `FrameMasks` by the live path, and `join_results` is `FrameMasks` on both.
  The new recording: low_flow's live `20261206-201530_LowMes` (26 s, one player; version 3, low_flow's -sim folder
  today) fed to the OAK4 (`replay` off), low_flow recording what the camera makes from it (masks,
  tracklets, poses, players), so no player is needed live; it becomes the simulator's folder in low_flow's settings
  files in its place, and the copy of deep_flow's `20261203-114356_DeepMeasurement` leaves low_flow's recordings if
  it is still there.
- **A2.** The groups of the solvers not picked look as live as the picked one's. Inactive is set only by the mirror,
  from its startup description (`BaseSettings.set_inactive`, `mirror.py`'s `_mark_inactive`), and the panel reads it
  once, as it builds a group: `page.py` adds `poser-inactive` and the controls set `locked` (the code); nothing carries
  a change after. Which group is live follows from the user's `solver` alone, so the settings declare it: a `Group`
  hint `active_when` (`group.py`, in the mirror's `_GROUP_HINTS`), a field's name and a value, e.g.
  `active_when=("solver", PressureSolver.MULTIGRID)`, the enum carried by its name as in settings files. The panel's
  group box binds the named field on the mirror and sets the group inactive on the mirror's instance when the value
  is not the hint's; `poser-inactive` toggles in place and a control's `locked` can change after it is built; each bind
  has its unbind on teardown. A group is inactive when `set_inactive` or its hint says so. The 2D and 3D pressure
  groups `jacobi`, `sor` and `multigrid` get the hint; no fluid code.

## B. The pressure wave in the 3D

The 2D has the pressure wave (FLUID_2D.md); the 3D has not, so the two flows differ in a setting and a look.

- **B1.** `Fluid3D` gets the 2D's `pressure.wave` (`enabled`, `speed`, `fade_time`), in the 2D's layout, and its method: the
  Crank–Nicolson screened solve of the step's mean pressure, the wave's term on the diagonal beside
  `pressure_reach.screening` in every solver and multigrid level, the carried pressure 2m − q_old, the old divergence
  measured after the projection, the absorbing open wall. The 3D has the solve, the screening, the three solvers and
  the walls per axis (`walls.glsl`'s `wall_pressure`); it lacks: the carried pressure and the old divergence as
  `Texture3D`s (R32F; the divergence R32F while the wave is on), the carried pressure's advection (`FieldAdvection`, by
  the cell-centered velocity) rescaled by dt / dt_last, the old divergence from the projected faces, the 2m − q_old
  pass, dt_last, and the absorbing wall per axis with its factor from each level's own cell (the multigrid halves only
  some axes a level, `coarsening`). Off by default; off, no pass of it runs. The 3D's face velocity makes the
  divergence and gradient the solve's own Laplacian, so the 2D's slight gain at closed walls should not show
  (inferred). deep_flow's settings file gets the group, off; the settings test's 2D-only allowance for `wave` goes;
  FLUID_3D.md's "The pressure" holds the wave, FLUID_2D.md links to it. No 3D harness exists yet:
  `scripts/fluid_3d_check.py` is written for its check, on the 2D's `fluid_2d_check.py`.

## C. The bridge's clock

- **C1.** The fluid's input steps unevenly: the bridge steps once per capture and the fluid once per tick, and both
  apps hand the fluid the bridge's last outputs each tick, so at 50 fps on 60 Hz one capture's input is held two ticks
  of six, and at 60 on 60 the captures drift across the ticks, two in one, none in the next (the code). The wave sends
  that beat out as ripples: on the harness 0.175 of the rms speed changes frame to frame against 0.066 pushed every
  tick, 0.064 without the wave (measured). The bridge's goal is to hold the motion between the camera's frames, so
  the fix is the bridge's: it still steps once per capture, and each tick hands out its outputs at one target time,
  predicted from its last two captures; the target is the tick's time less the newest capture's typical age, measured
  and smoothed, so the prediction reaches about one capture interval and adds no latency. The amounts and the color
  take the largest over the captures since the last hand-out, as `FrameMax` does; predicted amounts are held at 0 or
  more. In the shared `Bridge` and `BridgeLayer`, 2D and 3D (the z positions too); FLOW.md, TIMING.md, BRIDGE_3D.md
  and BRIDGE_2D.md say when the bridge steps.

## D. The mask's alignment

- **D1.** On the camera route the camera's mask does not line up with the image (Matthias, 2026-12-06, in the app).
  The cause is to be found, then fixed where it is made. Candidates, unchecked: the detector's 640 × 512 mask against
  the frame's 992 × 800, the straightening, the mirror, the crop or letterbox of the detector's input, and the guide
  of its edge onto the view's image (`ViewMask.guide`).

Each step updates the documents it makes stale.

After this plan, hd_trio is rebuilt onto the shared 2D flow, in a plan of its own, and gets the pressure wave with
it.

## Checks

| Step     | Check                                                                                               |
|----------|-----------------------------------------------------------------------------------------------------|
| A1       | the masks' `TrackCodec` round trip in the camera pipeline's unit tests (each slot back after lossy coding, the slots line exact); ffprobe shows the masks stream by its title and the slots jsonl; low_flow -sim on the new recording, camera route: the show not empty, green tracklets |
| A2       | the settings and panel tests (the hint carried by the mirror, a change of the named field greying and ungreying the group, the unbind on teardown); then in the panel: the solver switched, the other groups greyed and locked, the picked one live |
| B1       | `scripts/fluid_3d_check.py`, the 2D's wave cases on the 3D: the front at c × t (1 and 10 L/s), carried with a flow, closed walls reflecting, open walls letting it out straight on and about 17% at 45°, a ripple's energy kept, the fade, a changing dt, c very large the same as today's solve; then in deep_flow |
| C1       | `scripts/fluid_2d_check.py`: captures at 50 on 60 and at 60 on 60 drifting, against an input new every tick: the change frame to frame near the every-tick value, the noise of the prediction on the bridge's outputs; then in both apps |
| D1       | low_flow -sim on A1's recording, camera route: the mask over the image in the view's monitor, its edges on the player (Matthias, by eye) |

## Rules it touches

- Keep settings files in sync with code changes: A1, B1.
- Shaders get checked in a GPU harness: B1, C1.
- Similar things share the noun and differ by a qualifier: B1.
- Fix a problem where it is made, not where it shows: A1 (the masks' producer declares them, not the view), A2 (the settings declare which group is live), C1 (the bridge, not the fluid or the wave), D1.
- Settings connect the user and a component, not two components: A2 (no fluid code drives the panel).
- Components that `bind()` must `unbind()` the same callbacks on teardown: A2 (the group box's bind).
- Remove obsolete pathways instead of leaving parallel legacy ones: A1 (no replay-only branch without masks).- Prefer the design with the lower latency, measured in the context of the app: C1 (predicted, not interpolated).
- A stage that only needs the latest value, like the render, reads it at its own tick: C1.
- A plan is named after the package, app or folder it is for, and sits in it: this plan, in `apps/low_flow`.
