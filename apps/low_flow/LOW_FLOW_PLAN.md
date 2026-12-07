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


## A. The wave's flicker

With the wave on, small waves flicker everywhere between the big ones, not only where the player pushes (Matthias,
in the app). On the harness (`fluid_2d_check.py --wave flicker`, low_flow's `wave.json`: c 0.372 L/s, `fade_time`
6.4 s; a smooth push new every tick, so no input beat; 2026-12-07, after b1e44e08) the velocity changes 0.0131 L/s
rms frame to frame with the wave against 0.00049 without, the same at one V-cycle and at four; 93% of that change is
in waves 8 to 32 cells long, whose change correlates −0.21 to −0.31 with the next frame's (measured). Crank–Nicolson
turns a 16-cell wave at that c by 105° a frame (cos −0.27), an 8-cell one by 138°, a 128-cell one by 19° (cos 0.95,
measured +0.91): the bands follow its turn (worked out). So the flicker is the wave's own short waves, 8 to 32 cells,
turning faster than a frame can show, kept undamped by Crank–Nicolson (`WavePressure2D`, `WavePressure3D`); not the
input's timing and not the solve.

- **A1.** The wave steps by BDF2, the textbook step that damps the waves a frame cannot show and leaves the big ones
  nearly as they are, with no value to pick (a θ-scheme's θ would be one). At low_flow's c it keeps per frame 0.67 of
  a 16-cell wave (0.02 after 10 frames), 0.88 of a 32-cell, 0.978 of a 64-cell, 0.998 of a 128-cell (worked out).
  The solve finds the new pressure itself, not the Crank–Nicolson mean: `q_new = 2m − q_old` (`WavePressure2D`,
  `WavePressure3D`) and D_old go, and the pressure of two steps back is kept, carried with the last one in one RG32F
  texture, so the carry stays one pass. The weights follow the ratio of the last two steps (variable-step BDF2), as the
  time step may change from frame to frame (`TimeStepMode.MEASURED`). The open wall's absorbing condition steps by
  BDF2 too (`wall_pressure`, `wall_pressure_known` in `walls_2d.glsl` and `walls.glsl`), so the wall and the water
  step alike. In the 2D and the 3D; with the wave off nothing changes. The harness's `front` case takes BDF2's speed
  in place of `cn_speed`, and its `ripple` case the app's sizes (a 0.05 L ripple at the app's c) rather than 0.1 L at
  10 L/s, whose survival Crank–Nicolson was chosen for. FLUID_2D.md and FLUID_3D.md's "The pressure wave" follow.

## B. The mask's alignment

- **B1.** On the camera route the camera's mask does not line up with the image (Matthias, 2026-12-06, in the app).
  The mask's place is right: on `20261207-002218_LowMes` the PC's straightened image is the camera's (0.42 of 255
  apart, no shift) and the mask's box is the player's roi to 0.008 of the frame over 901 frames (measured, offline).
  Left: the guided filter moving its edge onto the view's image (`ViewMask.guide`, `edge_contrast` 0.03 takes almost
  any background texture for an edge), or the detector's coarse mask itself (inferred); the view's monitor shows
  `cut` (before the filter) against `mask` (after).

## Open questions

- **The bridge's clock.** Does the input's beat still show once the wave's flicker is gone? The fluid's input steps
  unevenly: the bridge steps once per capture and the fluid once per tick, so at 50 fps on 60 Hz one capture's input
  is held two ticks of six, and at 60 on 60 the captures drift across the ticks, two in one, none in the next (the
  code). On the harness 0.175 of the rms speed changes frame to frame against 0.066 pushed every tick, 0.064 without
  the wave (measured; which waves make that change is not). Worked out: the bridge steps once per tick, on the fluid's
  clock, and first carries the newest motion, its mask and its color forward to the tick: the position along the
  motion itself (the advection the fluid does, the motion spread one reach wide first so the leading edge moves) and
  the speed by its change over the last two captures (dead reckoning), never past 0 or turned; then its filters run as
  now, already stepping in seconds (`decay_weight`, the code). The move reaches from the newest capture's time to the
  tick's time less the captures' typical age, smoothed over a fixed time: up to about one capture interval, no latency
  added; interpolation (one interval more) is not an option (Matthias). `BridgeInput` takes the velocity's capture
  time and the tick's time in place of `same_tick`; `FrameMax` and the merging go. The move's schedule in the shared
  `Bridge` and `BridgeLayer`, its kernel in each of `Bridge2D` and `Bridge3D` (its z positions too); low_flow and
  deep_flow step the bridge each tick; the harness gets a bridge and a capture schedule, TIMING.md a row for the
  bridge per tick with the move.

Each step updates the documents it makes stale.

After this plan, hd_trio is rebuilt onto the shared 2D flow, in a plan of its own, and gets the pressure wave with
it.

## Checks

| Step     | Check                                                                                               |
|----------|-----------------------------------------------------------------------------------------------------|
| A1       | `scripts/fluid_2d_check.py --wave` and `scripts/fluid_3d_check.py`: every case passes; the `flicker` case's 8–32 cell band a fraction of today's change, its frame to next 0 or more; the front's speed held against BDF2's, the fade's energy as today; with the wave off the solve the same to the bit; then low_flow with `wave.json` (Matthias, by eye: no flicker) |
| B1       | low_flow -sim on `20261207-002218_LowMes`, camera route: the mask over the image in the view's monitor, its edges on the player (Matthias, by eye) |

## Rules it touches

- Shaders get checked in a GPU harness: A1.
- Fix a problem where it is made, not where it shows: A1 (the wave's step, not the bridge or the input), B1.
- Prefer the design with the lower latency, measured in the context of the app: A1 (no pass added).
- A setting's default is the textbook value: A1 (BDF2 has no value to pick).
- A plan is named after the package, app or folder it is for, and sits in it: this plan, in `apps/low_flow`.
