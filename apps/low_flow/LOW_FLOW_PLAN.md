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


## A. The wave's open wall

- **A1.** The open wall's absorbing condition (Engquist and Majda, stepped by the trapezoid) takes the pressure on the
  wall's face at the new and the old moment. The new is the face's own, (inside + ghost) / 2; the old comes from a
  stand-in: the 2D's cell inside, the 3D's linear extrapolation from the two cells inside (`wall_carried`), which send
  back 1.2% and 0.9% of a front straight on (measured). The textbook form keeps the face's old value: the carried
  pressure's ghost ring, one value beyond each open wall cell, stepped with the cells by 2m − q_old (m the face's
  mean, so the face is (inside + ghost) / 2 at both moments), rescaled by dt / dt_last and faded as they are, left
  alone by the advection. The same in the 2D and the 3D; `wall_carried` goes. Only the wave's passes read it; with
  the wave off nothing changes: no ring, no pass, the walls and the solve as today. FLUID_3D.md's "The pressure
  wave" and FLUID_2D.md follow.

## B. The bridge's clock

- **B1.** The fluid's input steps unevenly: the bridge steps once per capture and the fluid once per tick, and both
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

## C. The mask's alignment

- **C1.** On the camera route the camera's mask does not line up with the image (Matthias, 2026-12-06, in the app).
  The mask's place is right: on `20261207-002218_LowMes` the PC's straightened image is the camera's (0.42 of 255
  apart, no shift) and the mask's box is the player's roi to 0.008 of the frame over 901 frames (measured, offline).
  Left: the guided filter moving its edge onto the view's image (`ViewMask.guide`, `edge_contrast` 0.03 takes almost
  any background texture for an edge), or the detector's coarse mask itself (inferred); the view's monitor shows
  `cut` (before the filter) against `mask` (after).

Each step updates the documents it makes stale.

After this plan, hd_trio is rebuilt onto the shared 2D flow, in a plan of its own, and gets the pressure wave with
it.

## Checks

| Step     | Check                                                                                               |
|----------|-----------------------------------------------------------------------------------------------------|
| A1       | `scripts/fluid_2d_check.py --wave` and `scripts/fluid_3d_check.py`: every case passes, the open wall's return straight on at or below today's (2D 0.012, 3D 0.009) and near 17% at 45°; with the wave off the solve the same to the bit as before |
| B1       | `scripts/fluid_2d_check.py`: captures at 50 on 60 and at 60 on 60 drifting, against an input new every tick: the change frame to frame near the every-tick value, the noise of the prediction on the bridge's outputs; then in both apps |
| C1       | low_flow -sim on `20261207-002218_LowMes`, camera route: the mask over the image in the view's monitor, its edges on the player (Matthias, by eye) |

## Rules it touches

- Shaders get checked in a GPU harness: A1, B1.
- Fix a problem where it is made, not where it shows: A1 (the face's old value kept, not stood in for), B1 (the bridge, not the fluid or the wave), C1.
- Prefer the design with the lower latency, measured in the context of the app: B1 (predicted, not interpolated).
- A stage that only needs the latest value, like the render, reads it at its own tick: B1.
- A plan is named after the package, app or folder it is for, and sits in it: this plan, in `apps/low_flow`.
