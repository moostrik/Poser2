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


## A. The pressure wave

An exploration: it is built to see its results, and stays only if it is liked. It is built after the flow plan's
shorter-side unit ([FLOW_PLAN.md, line H](../../modules/flow/FLOW_PLAN.md#h-one-unit-across-the-stages-every-setting-in-it)).

A push reaches the whole field at once, as incompressible water does; `pressure.reach` (built, FLUID_3D.md's "The
pressure") limits how far. The pressure becomes a wave too, so a push travels instead of arriving at once.

- **A1.** The pressure wave in the 2D only, the new group `pressure.wave`: `enabled` (off: the solve as now),
  `speed` (widths/s) and `fade_time` (s, to 1% as the other fade_times; 0 = never). The source is the textbook's
  artificial compressibility (Chorin 1967), the wave's speed its artificial speed of sound, with the pressure carried along by the water, the low-Mach form of a
  compressible fluid's pressure: ∂P/∂t + u·∇P = −c² ∇·u, and the velocity takes its gradient, so a push runs outward
  as a front at c, carried a little by the water it runs through (faster with the flow than against it, seen where c
  is near the water's speed); the far corner answers when the front arrives, not weaker, and the water can overshoot
  and swing back, ripples. Stepped explicitly it holds only while a front crosses less than a cell a step, c < 0.056
  widths/s at 60 fps and 1080 wide (the width crossed in 18 s, the height in 32 s; portrait 1080×1920). Stepped by
  Crank–Nicolson, the trapezoidal step, it holds at every speed (1 width/s crosses the width in 1 s and the height in
  1.8 s, 10 widths/s the height in 0.18 s) and keeps a wave's energy, where backward
  Euler would damp every ripple shorter than about 2π c dt within frames. The damped form, ∂P/∂t + u·∇P = −c² ∇·u −
  P/τ, τ = fade_time / ln 100, stepped by the trapezoid on all three terms, in the code's pressure q = dt × P (the
  gradient subtracts ∇q with no dt, `gradient.frag`): the gradient subtracts the Crank–Nicolson mean m = dt (P_old +
  P_new) / 2, found by the screened solve
  ∇²m − (1 + dt/(2τ)) m / (c dt / 2)² = ∇·u* + D_old − q_old / (c dt / 2)²,
  with u* the velocity before the projection, D_old the divergence of the last step's velocity before the advection
  (0 at c → ∞, so then it is today's solve), q_old the last step's carried pressure advected by the velocity (the
  advection's shader) and rescaled by dt / dt_last, as the measured step changes frame to frame; the new carried
  pressure is 2m − q_old. The wave term sits on the diagonal beside `pressure_reach.screening`, added to it, not inside
  it (the 3D uses screening); the same multigrid, three passes more than today (the advection, D_old, 2m − q_old), no
  sub-steps. With `pressure.enabled` off there is no pressure, so no wave either. Closed walls reflect a front; open
  walls let it out, the textbook's absorbing wall (Engquist and Majda 1977, first order: ∂P/∂t + c ∂P/∂n = 0 on the
  face), where the pressure 0 on the face would reflect it inverted. `wave.speed`'s field default 1 width/s (the width
  crossed in 1 s, the height in 1.8 s); `wave` is off in the settings files.
  What the code does not have yet: a texture for the carried pressure (not `_pressure_fbo`'s back buffer, Jacobi's
  ping-pong); Fluid2D keeps dt_last; the pressure's advection reads the open walls' ghost (it reads CLAMP_TO_EDGE,
  closed-style, today); the absorbing wall's linear part in `walls_2d.glsl`, its known part in the fine level's
  right-hand side only; the mean subtraction (`fluid_2d.py`) runs only when both diagonal terms are 0; the R16F
  divergence target's precision checked with the carried term added (R32F if needed); a 2D GPU harness for the checks,
  built on `scripts/monitor_harness.py` (the repo has none). `test_fluid_2d_settings.py` allows a named list of 2D-only
  settings, the `wave` group, and FLUID_2D.md's "The settings" says so. The 3D follows later, in a step of its own, if
  the look is liked.

## B. The 2D fluid

The 3D fluid's features that have a meaning on a plane, each as the 2D's own kernels, each checked in the GPU
harness and seen in low_flow; the march's light, shadows and fog need a depth and stay 3D only:

- **B1.** The one-pass buoyancy in -sim: the GPU fluid time (built and checked on the GPU 2026-11-19, as the 3D's:
  one draw against the two it replaced within one step of the velocity's half precision, skipped at gravity 0).
  low_flow's settings file has gravity down the screen at deep_flow's length, (0, −0.02).

Each step updates the documents it makes stale (FLOW.md, MOTION.md, TIMING.md).

After this plan, hd_trio is rebuilt onto the shared 2D flow, in a plan of its own, and gets the pressure wave with
it if it stays.

## Checks

| Step     | Check                                                                                               |
|----------|-----------------------------------------------------------------------------------------------------|
| A1       | GPU harness, the 2D, the walls closed and open: a point push's front at c × t (1 and 10 widths/s, no sub-steps), carried with a flow; its energy kept with `wave.fade_time` 0, a ripple of 0.1 widths at 10 widths/s surviving; a closed wall reflecting it, an open one letting it out; `wave.fade_time` settling it; a dt changing frame to frame without a kick; c very large the same as today's solve; then in the app |
| B1       | -sim, the GPU fluid time                                                                            |

## Rules it touches

- Keep settings files in sync with code changes: A1.
- Shaders get checked in a GPU harness: A1.
- Prefer the textbook unit for a quantity: A1 in widths/s and s.
- Similar things share the noun and differ by a qualifier: A1 (`wave.fade_time`).
- Name a concept by its textbook word, and use that one word everywhere the concept appears: A1 (`wave.speed`).
- Prefer the design with the lower latency, measured in the context of the app: A1, B1.
- A plan is named after the package, app or folder it is for, and sits in it: this plan, in `apps/low_flow`.
