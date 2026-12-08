# The flow's plan

What is next for the flow, the one place that says it: the main lines (A to I), along the flow's chain (the view,
the motion, the bridge, the fluid's physics, its look), then those across the stages; each line's steps in the
order they are worked (B1, B2, ...), what is not decided as a question; what is parked. A built step leaves the
plan; the others keep their numbers. How each stage works is in its own document ([FLOW.md](FLOW.md) lists
them); a step links to the section it changes. **(deduction)** marks what is inferred, **(site fact)** what the
operator saw.

## Main lines

| #   | Line                                                                         | State                             | Documents                                          |
|-----|------------------------------------------------------------------------------|-----------------------------------|----------------------------------------------------|
| A   | [The measurements](#a-the-measurements)                                      | built                             | [FLOW.md](FLOW.md#the-goals)                       |
| B   | [The view](#b-the-view)                                                      | built; B3 the checks              | [VIEW.md](VIEW.md)                                 |
| C   | [The motion](#c-the-motion)                                                  | built; C2 values, C3 range        | [MOTION.md](MOTION.md)                             |
| D   | [The bridge](#d-the-bridge)                                                  | built; D6 the checks              | [BRIDGE_3D.md](BRIDGE_3D.md)                       |
| E   | [The 3D fluid's physics](#e-the-3d-fluids-physics)                           | built; E6 the app's check         | [FLUID_3D.md](FLUID_3D.md)                         |
| F   | [The 3D fluid's look at 4K](#f-the-3d-fluids-look-at-4k)                     | F1, F2 white                      | [FLUID_3D.md](FLUID_3D.md), [TIMING.md](TIMING.md) |
| I   | [The 2D flow follows the 3D](#i-the-2d-flow-follows-the-3d)                  | in low_flow's plan                | [FLOW.md](FLOW.md)                                 |
| J   | [The units](#j-the-units)                                                    | J1–J6; J3 waits on a measurement  | [BRIDGE_3D.md](BRIDGE_3D.md), [FLUID_3D.md](FLUID_3D.md), [MONITOR.md](MONITOR.md) |

E6 needs the operator at the screen; the other lines go on meanwhile.

The apps and the modules held up to the rules are in [REFACTOR_PLAN.md](../../REFACTOR_PLAN.md); recording and
-sim, deep_flow's live checks among them, theirs, [RECORDING_PLAN.md](../recording/RECORDING_PLAN.md). The
chain's timing is in [TIMING.md](TIMING.md) and [INPUT_THREADS.md](INPUT_THREADS.md#the-cadence).

The 3D fluid's lines are weighed by [its goal](FLUID_3D.md#the-goal): sharp, translucent ink patterns, layers
distinct.

## A. The measurements

Built: the rules in `.claude/rules/flow.md`, "Flow measurements"; the motion's measuring, its recordings and its
tables in [MOTION.md's settings](MOTION.md#the-settings); the view's baseline in [VIEW.md](VIEW.md#the-depth);
the recordings gone and what that means for their tables in [FLOW.md](FLOW.md#recordings-gone).

Further measurements on the motion are free where a result points to something (Matthias, 2026-11-16), each
stated before it is made.

## B. The view

Its goal and what is built: [VIEW.md](VIEW.md). New points go here.

- **B3.** The checks, in deep_flow with the camera and a player in view: the cadence of the view's outputs; the
  view's outputs on the monitors; the depth's edges on the measure recording (z's step inside the body, z's noise
  at the edge and inside); the dye at drag 0.

## C. The motion

From line A's measurements (four recordings, every frame) and the short runs after it (one capture of hands and of
measure): z needs smoothing to be quiet, and what cuts a large, fast z most is a long smooth (kept 84% at 25 ms,
43% at 100), which the catch-up gives back (82 to 85%) at almost no noise at rest; the dead zone costs z and lag
with smoothing and is the quiet one only without; `tolerance` and `same_surface` show no effect; the x/y solve,
the step filter and z's window earn their place. The aim: quiet at rest, the most z kept, the least lag.

Built (2026-11-17): the 1€ filter's rule in place of the catch-up; one setting per job (`edge` within a frame,
`max_speed` between frames, `rest_speed` and `halving_speed` for z's smoothing, `tolerance` and `same_surface` gone);
(2026-11-18) the measuring's sums on the GPU, the 1€ rule opened by the track's own speed too, the stop's ms;
(2026-11-21) the depth's confidence through the motion, z's gate in disparity sized by its noise with a one-frame
coast (`depth_noise`), the coasting column; described in [MOTION.md](MOTION.md#z-the-depth-velocity) with their
tables.

Tried and undone (2026-11-17): the dead zone before the filter, a backlash on the measured depth. Quieter at
rest and later: the filter sees nothing until the zone opens, so its lag comes after the zone's where the two
overlap now (hands, unsmoothed, `dead_zone` 0.02: 52 ms against 7; `smooth` 25: 90 against 65; measure's still
noise 2.4 / 3.1 against 9.1 / 5.1).

- **C2.** The values, measured 2026-11-17 on the four recordings, the tables in MOTION.md
  ([the motion's values](MOTION.md#depth_velocity-z)); the surfaces in the mask that are not the player left
  out by `exclude` in each recording's `segments.json`. Proposed: `levels` 5, z's `threshold` 0.5 or 1 by
  eye; `max_speed` stays 6 (its job is another surface at the player's edge, which `exclude` leaves out of
  these runs, and it was tested before); `smooth_like_z` off; `halving_speed` stays 0.5: since the 1€ rule opens on
  the track's own speed (2026-11-18) it lags 4 ms on hands at a still noise of 0.64, 0.25 lags 2 ms at 3.7.
  `levels` 5 measured again after C5 (MOTION.md): x/y follows 20% more, z 1 ms less lag, a later stop on hands; the defaults then set with Matthias at the PC, MOTION.md's reasons following, the settings file
  when he saves it.
- **C3.** The range. `edge` and the thresholds are in meters or px, tuned at 0.65–1.5 m; stereo noise grows
  with the square of the distance, so at 2–3.5 m they may need to be in disparity **(deduction)**. z's gate is in
  disparity since 2026-11-21, sized by the noise. A recording at 2–3.5 m, with the camera in its place, and the
  same rows measured there.
- **C8.** The A/B of the depth's confidence through the motion needs a recording with it and a player moving. No
  recording with a confidence is kept: the two probes of 2026-11-21 were made to measure the encoder and are deleted.

Tried and undone (2026-11-21), C6: each sample of z's window weighted by the depth's confidence; it cut the
edge's z noise and stopped z later, its rows in [MOTION.md](MOTION.md#depth_velocity-z).

## D. The bridge

What is built: [BRIDGE_3D.md](BRIDGE_3D.md), and what the fluid does with it,
[FLUID_3D.md](FLUID_3D.md#the-inputs).

The expansion is a source of volume where the body is, a fountain: water is made there and flows out. Seen in the
app, 2026-11-17, with the `mask` share: it works; with the trail alone it hardly shows, as the velocity's drag holds
the same water **(site fact)**.

Built (2026-11-17): the density's color with its coverage, and its amount apart (Porter and Duff 1984: alpha is
coverage); the luma matte in the view ([VIEW.md](VIEW.md#the-stage)), the bridge's two outputs
([BRIDGE_3D.md](BRIDGE_3D.md#the-mix)); the density's blend, over or added, and its color space, RGB or Oklab
([FLUID_3D.md](FLUID_3D.md#the-densitys-blend)), committed before the app's check on Matthias's word. Built
(2026-11-18): the view's white balance; the density's color a stage of its own between the view and the motion
([COLOR.md](COLOR.md)); the bridge's `readings` group named `filters`.

- **D6.** The checks. In the app: no dark rim at any gain; the luma matte from 0 to 1; `over` leaves no patches
  where the input meets older density; `fill` against `over`; `add` builds up without going white; `oklab`
  mixes without turning muddy; the monitor's `IMAGE` shows what the composite shows; `color.white_balance`
  pulls a warm room light to white. The injection's and the march's times measured again, with -sim while
  Matthias is away; the settings file saved after.

## E. The 3D fluid's physics

The temperature as the textbook has it (Fedkiw, Stam, Jensen 2001; Bridson 2015; GPU Gems 3 ch. 30): the
warmth and the dye passive scalars carried by the same projected velocity; the buoyancy (sink × amount −
buoyancy × warmth) along gravity, at the faces, added before the projection; the heat leaves by mixing and by
cooling toward the room's. Built (2026-11-18): the order, the density's weight by its amount, the warmth from
the room's, the warmth from the motion alone; checked in the GPU harness ([FLUID_3D.md](FLUID_3D.md#the-buoyancy)).
Built (2026-11-18): gravity under `input`, the sink the density's, the temperature carried as the density is; an
`enabled` in every fluid step that can be off, a step running while enabled and its strength above 0.
Built (2026-11-19): the buoyancy in one pass, `AddToFaces3D`'s buoyancy mode, the warmth read only while the lift
is on, skipped at gravity 0 too, the force at the cells only for its monitor; checked in the GPU harness, the faces
the two passes' within the force's half precision, the pass 0.114 ms against 0.152 ms (`fluid_pass_check.py`).

- **E6.** Checked in the app, in its own panel: what the temperature does to the water and whether it works,
  with `buoyancy` above 0.

## F. The 3D fluid's look at 4K

What is built: [FLUID_3D.md](FLUID_3D.md#the-density).

- **F1.** The blobs' and the surface's p95: a sprite that grows to twice `radius` on a strong drop fills four
  times the pixels; the cut at 2 sigma and the lower cap ([TIMING.md](TIMING.md#the-particles-1)), judged on the
  look.
- **F2.** White by choice, in the shown image only, the stored density untouched. First, FLUID_3D.md states how the
  march mixes the density's colors now: as light, adding, or as ink, absorbing. Then one setting in the march,
  `highlight_white`: how far the brightest, densest parts go toward white, 0 = the pure color. After the march has
  summed a pixel's light, a shoulder as film has: as the pixel's brightness nears full, its color loses saturation
  toward white and keeps its hue (in Oklab, a and b shrink as L rises). Thin density keeps its color; only where it
  piles up does it whiten. If the march is ink, white comes another way, the background through thin density, and
  the step is planned again. Checked in the app: at 0 the colors as stored; turned up, the dense cores whiten and
  the thin edges stay colored.

## I. The 2D flow follows the 3D

Its plan is low_flow's ([LOW_FLOW_PLAN.md](../../apps/low_flow/LOW_FLOW_PLAN.md)):
the app on the 2D flow, the 2D motion, bridge and fluid as their own kernels beside the 3D's.

## J. The units

The speeds are in L/s from the motion on; the dye's scale is not. The body's speeds, measured (a result,
2026-12-08, 07e13561a, low_flow -sim on `20261207-002218_LowMes`, flow `wave.json`, the 30 s after the first 10,
1499 frames at 50 fps, one run), in L/s over the mask, each a frame's value, the median over the frames:

| Texture               | p50   | p95  | p99  | max  |
|-----------------------|-------|------|------|------|
| motion \|x, y\|       | 0.028 | 0.33 | 0.43 | 0.55 |
| bridge density amount | 0.049 | 0.38 | 0.49 | 0.57 |

A fast move's frame max is 2.3 L/s (p95 over the frames), 6.1 at most. J1–J3 change the 2D and the 3D together, since
they share the bridge's settings and the fluids' injection; J4–J6 are the 3D's own.

- **J1.** The reference speed. The amount's scale is a bare gain in two places: the fluid's `density_gain` (5:
  fully dyed at 0.2 L/s, under the body's p95) and the bridge's cap at 1 L/s on the temperature and the expansion,
  times the fluid's `temperature_gain`. The `mask` share, a presence, is summed with the speeds and so takes the
  gain too: at gain 5, 0.2 is already fully there, and only its first steps of 0.05 do anything. Each amount the
  bridge makes (density, temperature, expansion) gets a `reference_speed` (L/s) in `AmountMixSettings`
  (`bridge/bridge_settings.py`, both bridges'): its presence is the readings' sum / `reference_speed` plus the
  mask's share, not divided (today's 0.01 becomes 0.05), capped at 1 in `_mix_amount` of `Bridge2D` and `Bridge3D`;
  default 0.5 L/s, the body's fast pixels; its description "Speed at which the presence saturates: the player fully there (L/s)". The fluids' `density_gain` goes: `uGain` leaves `density_blend.glsl`,
  and so from `Fluid2D` and `Fluid3D` and every injection that reads `density_amount` (the density, the fine
  density's amount, the particles). `ADD` is capped too: a source of at most fully dyed per second.
  `temperature_gain` keeps its sign and size. The settings files of deep_flow, hd_trio and low_flow are converted
  so the look stays: the density's `reference_speed` = 1 / `density_gain`; the temperature's 1 / |gain| with the
  gain's sign kept as ±1 where |gain| ≥ 1, else `reference_speed` 1 and the gain kept; the expansion's 1, since it
  is capped at 1 L/s today with no gain. Checked by a unit test of
  the amount's math against today's (gain × amount, capped), and a -sim run of each app judged by eye.
- **J2.** How the dye goes in. Under `OVER` every cell the body reaches ends fully dyed (`blend_density`); the
  gain, the drag, the coverage and the weight set only how fast. The level blend exists: `FILL` draws the cell
  toward its presence × its color over `density_drag`, so a slow arm leaves faint dye and a fast one full. The
  `mask` share needs it most: under `OVER` a still player's share fills the silhouette to full at any value, so
  only about 0.01 looks right, and stays a fill speed there; under `FILL`, 0.3 holds a still player at 30%, over
  its whole range. The step: `OVER` and `FILL` compared on screen after J1, and the mask share's step 0.01.
  Question, after the comparison: does one replace the other?
- **J3.** The monitors' scale. Scale 1 draws 1 in the texture's unit at full, so the body's velocity (0.5 L/s at
  most) needs 58.9 to show. A port carries its nominal value, the value drawn full at scale 1, set by the stage that
  knows its unit (`Port.nominal_value`): the motion's and the bridge's velocities 0.5 L/s, their accelerations their
  own, the presences and the densities 1; a port in another unit (the motion's uv per frame, the vorticity in 1/s,
  the pressure) its own or 1. The monitor divides by it; `REFERENCE_STEP`'s mapping of an acceleration goes into
  its nominal value. The scale stays, as a zoom. The viewports' saved scales (deep_flow, hd_trio's two, low_flow's two)
  go back to 1, not converted: the 58.9 was there only because scale 1 showed nothing. Checked by eye: if a
  monitor still needs about 30, the nominal value or the defaults are off, not the scale. The accelerations' nominal value waits on a
  measurement of the bridge's acceleration on the same recording (about 5 L/s² estimated **(deduction)**).
- **J4.** The z blur. Each pixel goes into the box as its point at its z position, blurred along z by a gaussian.
  The code calls it "the slab" (`slab.glsl`), the documents "the skin"; it gets one name, the z blur.
  - The rename: `input.spread` → `z_blur`, `slab.glsl` → `z_blur.glsl`, `slab_between` → `z_blur_between`; deep_flow's
    settings files and the documents follow. The `z_` keeps it apart from the bridge's `blur`, the trail's in x
    and y.
  - Its size stays the full width at half maximum in L, as the bridge's `blur` is, so the values and the look stay.
    Its description: "Thickness in z where the body is at least half there; full at its center, ADD and the
    expansion keep their total (L)".
  - The profile: a boundary value (the velocity's drag, `OVER`, `FILL`, the temperature) keeps peak 1, the body's
    presence in a cell, as Brinkman's mask χ is 1 inside a body. A source (`ADD`, and the expansion where it reads
    the blur **(deduction)**) takes total 1: divided by its area, σ √2π in the box's share, so its amount per second
    does not grow with `z_blur`.
  - FLUID_3D.md's z blur section says which inputs take the peak and which the total, and why, beside its inputs
    table's column of how each goes in.
  - Checked by a deep_flow -sim run judged by eye.
- **J5.** z in the box. The motion's z is the true speed in L at the player's depth (`z_gain` 1, MOTION.md), but
  the box maps near to far (m) onto `depth_ratio` L, so one true L of z travel is `view_span × d / (far − near)`
  of the box's depth: about 0.31 at 1.2 m with far 3.0, 0.57 with far 1.7 **(deduction)**. `z_gain` 0.4 stands in for
  it in every deep_flow file, right for neither crop. The conversion where z enters the fluid, per pixel from its
  depth d = near + z position × (far − near): c = `depth_ratio` × `view_span` × d / (far − near), on the z of the
  velocity and the acceleration (`add_to_faces_3d`) and on `z_blur` (now in true L). The
  `Injection` carries `view_span`, near and far beside its z positions, from the view's `DepthView` and crop;
  deep_flow's render (`deep_flow_render.py`) builds it.
  Not the box's depth from the crop: d differs per player and per pixel, and the grid and the composite follow
  `depth_ratio`. The bridge keeps z in true L/s, since its amounts take the length of x, y and z. `z_gain` stays
  the motion's knob on z's size; the files take `z_gain` / c at 1.2 m to keep the look (0.4 / 0.31 ≈ 1.3 at far
  3.0, 0.4 / 0.57 ≈ 0.7 at far 1.7), and `z_blur` / c the same way (0.237 / 0.31 ≈ 0.76, 0.237 / 0.57 ≈ 0.42).
  Checked by a deep_flow -sim run judged by eye.
- **J6.** The composite's brightness. `emission` is the glow of thick dye (1 = its own color) and `opacity` the
  L of fully dyed water that hides half of what is behind (`march_look`): emission–absorption in its textbook
  units, so no change of unit. Thin dye glows by emission × ln 2 / opacity × the dye's thickness in L, so the
  files' `emission` 17 and their 8× spread in brightness follow from thin dye (J4's peak, J5's z), not from a
  unit **(deduction)**. The step: after J1, J4 and J5, the composite's `transmittance` (1 clear, 0 fully blocked) as a port, and
  `emission` set again on screen.

The documents that change with it: [BRIDGE_3D.md](BRIDGE_3D.md) and [BRIDGE_2D.md](BRIDGE_2D.md) (the amounts),
[FLUID_3D.md](FLUID_3D.md) and [FLUID_2D.md](FLUID_2D.md) (the inputs, the blend, the z blur, z), and
[MONITOR.md](MONITOR.md) (the scale).

## Parked

Not worked on until asked for; each with what is known.

The 3D fluid's physics:

- The heat's diffusion: ∂T/∂t = k∇²T, solved implicitly as the viscosity is (Bridson 2015); left out, as Fedkiw
  2001 has none and the advection already blurs; added if it is missed.

The 3D fluid's look:

- The 4K upscale: depth in 3D at the grid and detail in 2D at 4K, a march at the grid's size, one
  edge-aware upscale of the flat result and a 4K detail layer advected by the grid's velocity; what
  was found is in [FLUID_3D.md](FLUID_3D.md#the-densitys-detail).
- The particles: how they combine with the fine density; the transfer curve in their march, whose slices hold a
  sum of the grid's layers, so the curve needs its point in that sum ([FLUID_3D.md](FLUID_3D.md#the-look)); their
  weight, splatted into an `r32ui` grid by fixed-point `imageAtomicAdd` (it needs integers), converted to the
  density volume the buoyancy reads.
- The density's detail carried by a flow map (BiMocq², Qu et al. 2019): the coordinates moved on
  the coarse grid and the 4K density read through them, baked every half second; its benefit to be
  shown first.
- Vortex particles shed by the body for swirls below the grid (He et al. 2011; Weißmann and
  Pinkall 2009).

Its speed at 4K:

- The sparse grid: each step a pass marks the 8 × 8 × 8 bricks whose velocity or density is above
  a floor, grown by one brick, into a list with an atomic counter; every pass but the pressure then
  runs `glDispatchComputeIndirect` over the list, one workgroup a brick, and a brick off the list
  keeps its values. The volumes stay dense: 24 GB holds them, so GVDB's atlas, which saves memory,
  buys nothing here. The multigrid's coarse levels stay whole, an eighth and less of the work. Its
  gain is the share of bricks off the list; first one cheap pass counts the active share on a
  recording, and the grid is built only if it is under half.
- MacCormack's cost at 4K: a 4K texel reads 41 texels a step against semi-Lagrangian's 16 (the
  predictor, the velocity again, the forward trace, the cell, the limiter's eight), 3.7 ms for the
  4K × 16 density, where each field's `advection` already lets the 4K density run semi-Lagrangian. The
  way down left: the predictor reading its eight texels itself and keeping their min and max for the
  limiter, about a fifth less **(deduction)**.

The body in the fluid:

- Obstacles with a velocity of their own: the fluid's obstacles (built, static, no caller today) with a solid
  face holding the obstacle's velocity instead of 0 (Bridson 2015, ch. 5), so a moving body pushes the water
  aside ahead of it and draws it in behind.

The cameras:

- The view's crop, mask and depth move to `modules/flow` when a second app takes the 3D flow; the color, deep_flow's
  look, stays in the app.
- A camera without depth, its mask from another source: deep_flow's mask is the depth's
  ([VIEW.md](VIEW.md#the-mask)); a mask from RVM, for a camera without depth, would come back from hd_trio, on
  the crop, cut into the view's window.
- A depth for a 2D camera: the 3D fluid puts a pixel in at its z position and nothing where it has none
  ([FLUID_3D.md](FLUID_3D.md#the-bodys-depth)), so a 2D camera gives it nothing. A depth made from the image
  (a monocular depth model) on the view would give the motion its z and z position as a depth camera's does.
  A single-frame model (Depth Anything V2) is good on a frame but flickers frame to frame, which the depth
  velocity would read as z; video models keep it consistent and stream: Video Depth Anything (its smallest
  model about 30 fps), Online Video Depth Anything (42 fps on an A100), FlashDepth (24 fps at 2K) **(site fact,
  from their papers, not measured here)**. Which one, its latency against the camera's, and whether its depth
  holds the depth velocity's needs is the first question.

## Rules it touches

- A built step leaves the plan; plans and commits: one commit per checked step, on the user's literal "go".

- Compare a result only with rows of the same recording, settings and code paths: C2.
- Ask to measure a time again when its pass's code or size changes: D6.
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names: B3, J1, J3, J4, J5, J6.
- Prefer the flow's textbook units: L, L/s, L/s², seconds: J1, J3, J5.
- Keep settings files in sync with code changes: J1, J3, J5.
- Remove obsolete pathways instead of leaving parallel legacy ones: J2.
- Fix a problem where it is made, not where it shows: J5.
- Keep `Field` descriptions to one short line of panel text: what the value is and its unit: J1.

Not designed yet, so their rules are not named: C3, F1, F2.
