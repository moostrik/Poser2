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

- **A1.** The replay shows no players: low_flow's -sim plays `20261201-210819_LowMeasure`, which has no players track.
  deep_flow's `20261203-114356_DeepMeasurement` holds all six tracks, one player in 2605 of 3098 frames (read from its
  metadata); low_flow plays four of them. It is copied into low_flow's recordings, as each app owns its data, and
  becomes the simulator's folder in low_flow's settings files.
- **A2.** A layer without settings (the show) cannot be removed from a viewport's list: `panel.css`'s rule that hides
  a card with no visible field hides its row, and the remove button in it. A row that is not foldable gets a class of
  its own (`LayerRow`), and the rule leaves it out.
- **A3.** The pressure's solver settings sit side by side, and which is whose is unclear. Each solver gets its group,
  in the 2D and the 3D alike: `pressure` holds `enabled`, `solver`, `reach`, then `jacobi` (`iterations`), `sor`
  (`iterations`, `relaxation`), `multigrid` (`cycles`) and the 2D's `wave`; the groups of the solvers not picked
  greyed, live. Every app's flow settings files follow.

## B. The pressure wave in the 3D

The 2D has the pressure wave (FLUID_2D.md); the 3D has not, so the two flows differ in a setting and a look.

- **B1.** `Fluid3D` gets the 2D's `pressure.wave` (`enabled`, `speed`, `fade_time`), in A3's layout, and its method: the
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
  FLUID_3D.md's "The pressure" holds the wave, FLUID_2D.md links to it.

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

Each step updates the documents it makes stale.

After this plan, hd_trio is rebuilt onto the shared 2D flow, in a plan of its own, and gets the pressure wave with
it.

## Checks

| Step     | Check                                                                                               |
|----------|-----------------------------------------------------------------------------------------------------|
| A1       | low_flow -sim on the copy: green tracklets, no players' health warning                              |
| A2       | the panel: the show added to a viewport, seen in its list and removed                               |
| A3       | the settings tests and every app's settings files loading; the panel greying the other solvers' groups |
| B1       | a 3D GPU harness, the 2D's wave cases on the 3D: the front at c × t (1 and 10 L/s), carried with a flow, closed walls reflecting, open walls letting it out straight on and about 17% at 45°, a ripple's energy kept, the fade, a changing dt, c very large the same as today's solve; then in deep_flow |
| C1       | `scripts/fluid_2d_check.py`: captures at 50 on 60 and at 60 on 60 drifting, against an input new every tick: the change frame to frame near the every-tick value, the noise of the prediction on the bridge's outputs; then in both apps |

## Rules it touches

- Keep settings files in sync with code changes: A1, A3, B1.
- Shaders get checked in a GPU harness: B1, C1.
- Similar things share the noun and differ by a qualifier: A3, B1.
- Fix a problem where it is made, not where it shows: A2, C1 (the bridge, not the fluid or the wave).
- Prefer the design with the lower latency, measured in the context of the app: C1 (predicted, not interpolated).
- A stage that only needs the latest value, like the render, reads it at its own tick: C1.
- A plan is named after the package, app or folder it is for, and sits in it: this plan, in `apps/low_flow`.
