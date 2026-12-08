# The flow's plan

What is next for the flow, the one place that says it: the main lines (A to H), along the flow's chain (the view,
the motion, the bridge, the fluid's physics, its look), then those across the stages; each line's steps in the
order they are worked (A1, A2, ...), what is not decided as a question; what is parked. A built step leaves the
plan, and the steps count what is in it now. How each stage works is in its own document ([FLOW.md](FLOW.md) lists
them); a step links to the section it changes. **(deduction)** marks what is inferred, **(site fact)** what the
operator saw.

## Main lines

| #   | Line                                                         | State                              | Documents                                                                                   |
|-----|--------------------------------------------------------------|------------------------------------|---------------------------------------------------------------------------------------------|
| A   | [The view](#a-the-view)                                      | A1 the checks                      | [VIEW.md](VIEW.md)                                                                          |
| B   | [The motion](#b-the-motion)                                  | B1 values, B2 range, B3 confidence | [MOTION.md](MOTION.md)                                                                      |
| C   | [The bridge](#c-the-bridge)                                  | C1 the checks                      | [BRIDGE_3D.md](BRIDGE_3D.md)                                                                |
| D   | [The 3D fluid's physics](#d-the-3d-fluids-physics)           | D1 the app's check                 | [FLUID_3D.md](FLUID_3D.md)                                                                  |
| E   | [The 3D fluid's look at 4K](#e-the-3d-fluids-look-at-4k)     | E1, E2 white                       | [FLUID_3D.md](FLUID_3D.md), [TIMING.md](TIMING.md)                                          |
| F   | [The 2D flow follows the 3D](#f-the-2d-flow-follows-the-3d)  | in low_flow's plan                 | [FLOW.md](FLOW.md)                                                                          |
| G   | [The units](#g-the-units)                                    | G1–G3; G2 waits on a measurement   | [BRIDGE_3D.md](BRIDGE_3D.md), [FLUID_3D.md](FLUID_3D.md), [MONITOR.md](MONITOR.md)          |
| H   | [The recordings](#h-the-recordings)                          | H1                                 | [OAK4.md](../camera/oak4/OAK4.md), [RECORDING.md](../recording/RECORDING.md), [VIDEO.md](../video/VIDEO.md) |

D1 needs the operator at the screen; the other lines go on meanwhile.

Recording and -sim, deep_flow's live checks among them, are in [RECORDING_PLAN.md](../recording/RECORDING_PLAN.md). The
chain's timing is in [TIMING.md](TIMING.md) and [INPUT_THREADS.md](INPUT_THREADS.md#the-cadence).

The 3D fluid's lines are weighed by [its goal](FLUID_3D.md#the-goal): sharp, translucent ink patterns, layers
distinct.

## A. The view

Its goal and what is built: [VIEW.md](VIEW.md). New points go here.

- **A1.** The checks, in deep_flow with the camera and a player in view: the cadence of the view's outputs; the
  view's outputs on the monitors; the depth's edges on the measure recording (z's step inside the body, z's noise
  at the edge and inside); the dye at drag 0.

## B. The motion

From the motion's measurements (four recordings, every frame) and the short runs after it (one capture of hands and of
measure): z needs smoothing to be quiet, and what cuts a large, fast z most is a long smooth (kept 84% at 25 ms,
43% at 100), which the catch-up gives back (82 to 85%) at almost no noise at rest; the dead zone costs z and lag
with smoothing and is the quiet one only without; `tolerance` and `same_surface` show no effect; the x/y solve,
the step filter and z's window earn their place. The aim: quiet at rest, the most z kept, the least lag.

Further measurements on the motion are free where a result points to something (Matthias, 2026-11-16), each
stated before it is made.

Tried and undone (2026-11-17): the dead zone before the filter, a backlash on the measured depth. Quieter at
rest and later: the filter sees nothing until the zone opens, so its lag comes after the zone's where the two
overlap now (hands, unsmoothed, `dead_zone` 0.02: 52 ms against 7; `smooth` 25: 90 against 65; measure's still
noise 2.4 / 3.1 against 9.1 / 5.1).

- **B1.** The values, measured 2026-11-17 on the four recordings, the tables in MOTION.md
  ([the motion's values](MOTION.md#depth_velocity-z)); the surfaces in the mask that are not the player left
  out by `exclude` in each recording's `segments.json`. Proposed: `levels` 5, z's `threshold` 0.5 or 1 by
  eye; `max_speed` stays 6 (its job is another surface at the player's edge, which `exclude` leaves out of
  these runs, and it was tested before); `smooth_like_z` off; `halving_speed` stays 0.5: since the 1€ rule opens on
  the track's own speed (2026-11-18) it lags 4 ms on hands at a still noise of 0.64, 0.25 lags 2 ms at 3.7.
  `levels` 5 measured again later (MOTION.md): x/y follows 20% more, z 1 ms less lag, a later stop on hands; the defaults then set with Matthias at the PC, MOTION.md's reasons following, the settings file
  when he saves it.
- **B2.** The range. `edge` and the thresholds are in meters or px, tuned at 0.65–1.5 m; stereo noise grows
  with the square of the distance, so at 2–3.5 m they may need to be in disparity **(deduction)**. z's gate is in
  disparity since 2026-11-21, sized by the noise. A recording at 2–3.5 m, with the camera in its place, and the
  same rows measured there.
- **B3.** The A/B of the depth's confidence through the motion needs a recording with it and a player moving. No
  recording with a confidence is kept: the two probes of 2026-11-21 were made to measure the encoder and are deleted.

Tried and undone (2026-11-21): each sample of z's window weighted by the depth's confidence; it cut the
edge's z noise and stopped z later, its rows in [MOTION.md](MOTION.md#depth_velocity-z).

## C. The bridge

What is built: [BRIDGE_3D.md](BRIDGE_3D.md), and what the fluid does with it,
[FLUID_3D.md](FLUID_3D.md#the-inputs).

The expansion is a source of volume where the body is, a fountain: water is made there and flows out. Seen in the
app, 2026-11-17, with the `mask` share: it works; with the trail alone it hardly shows, as the velocity's drag holds
the same water **(site fact)**.

- **C1.** The checks. In the app: no dark rim at any gain; the luma matte from 0 to 1; `over` leaves no patches
  where the input meets older density; `fill` against `over`; `add` builds up without going white; `oklab`
  mixes without turning muddy; the monitor's `IMAGE` shows what the composite shows; `color.white_balance`
  pulls a warm room light to white. The injection's and the march's times measured again, with -sim while
  Matthias is away; the settings file saved after.

## D. The 3D fluid's physics

The temperature as the textbook has it (Fedkiw, Stam, Jensen 2001; Bridson 2015; GPU Gems 3 ch. 30): the
warmth and the dye passive scalars carried by the same projected velocity; the buoyancy (sink × amount −
buoyancy × warmth) along gravity, at the faces, added before the projection; the heat leaves by mixing and by
cooling toward the room's ([FLUID_3D.md](FLUID_3D.md#the-buoyancy)).

- **D1.** Checked in the app, in its own panel: what the temperature does to the water and whether it works,
  with `buoyancy` above 0.

## E. The 3D fluid's look at 4K

What is built: [FLUID_3D.md](FLUID_3D.md#the-density).

- **E1.** The blobs' and the surface's p95: a sprite that grows to twice `radius` on a strong drop fills four
  times the pixels; the cut at 2 sigma and the lower cap ([TIMING.md](TIMING.md#the-particles-1)), judged on the
  look.
- **E2.** White by choice, in the shown image only, the stored density untouched. First, FLUID_3D.md states how the
  march mixes the density's colors now: as light, adding, or as ink, absorbing. Then one setting in the march,
  `highlight_white`: how far the brightest, densest parts go toward white, 0 = the pure color. After the march has
  summed a pixel's light, a shoulder as film has: as the pixel's brightness nears full, its color loses saturation
  toward white and keeps its hue (in Oklab, a and b shrink as L rises). Thin density keeps its color; only where it
  piles up does it whiten. If the march is ink, white comes another way, the background through thin density, and
  the step is planned again. Checked in the app: at 0 the colors as stored; turned up, the dense cores whiten and
  the thin edges stay colored.

## F. The 2D flow follows the 3D

Its plan is low_flow's ([LOW_FLOW_PLAN.md](../../apps/low_flow/LOW_FLOW_PLAN.md)):
the app on the 2D flow, the 2D motion, bridge and fluid as their own kernels beside the 3D's.

## G. The units

The speeds are in L/s from the motion on; the dye's scale is not. The body's speeds, measured (a result,
2026-12-08, 07e13561a, low_flow -sim on `20261207-002218_LowMes`, flow `wave.json`, the 30 s after the first 10,
1499 frames at 50 fps, one run), in L/s over the mask, each a frame's value, the median over the frames:

| Texture               | p50   | p95  | p99  | max  |
|-----------------------|-------|------|------|------|
| motion \|x, y\|       | 0.028 | 0.33 | 0.43 | 0.55 |
| bridge density amount | 0.049 | 0.38 | 0.49 | 0.57 |

A fast move's frame max is 2.3 L/s (p95 over the frames), 6.1 at most. G1 and G2 change the 2D and the 3D together, since
they share the bridge's settings and the fluids' injection; G3 is the 3D's own.

- **G1.** How the dye goes in. Under `OVER` every cell the body reaches ends fully dyed (`blend_density`); the
  presence, the drag, the coverage and the weight set only how fast. The level blend exists: `FILL` draws the cell
  toward its presence × its color over `density_drag`, so a slow arm leaves faint dye and a fast one full. The
  `mask` share needs it most: under `OVER` a still player's share fills the silhouette to full at any value, so
  only about 0.01 looks right, and stays a fill speed there; under `FILL`, 0.3 holds a still player at 30%, over
  its whole range. The step: `OVER` and `FILL` compared on screen with the reference speed.
  Question, after the comparison: does one replace the other?
- **G2.** The accelerations' nominal value. A monitor draws a port over its nominal value (`Port.nominal`); an
  acceleration's is 60 L/s² (`NOMINAL_ACCELERATION`, 1 L/s added in a reference step, as the monitor drew it
  before), not the body's. The step: the bridge's acceleration measured on the recording of the table above, and
  `NOMINAL_ACCELERATION` set from it (about 5 L/s² estimated **(deduction)**).
- **G3.** The composite's brightness. `emission` is the glow of thick dye (1 = its own color) and `opacity` the
  L of fully dyed water that hides half of what is behind (`march_look`): emission–absorption in its textbook
  units, so no change of unit. Thin dye glows by emission × ln 2 / opacity × the dye's thickness in L, so the
  files' `emission` 17 and their 8× spread in brightness follow from thin dye (the z blur's peak, z in the box), not from a
  unit **(deduction)**. The step: `emission` set again on screen, with the `transmittance` port beside the look.

The documents that change with it: [BRIDGE_3D.md](BRIDGE_3D.md) and [BRIDGE_2D.md](BRIDGE_2D.md) (the amounts),
[FLUID_3D.md](FLUID_3D.md) and [FLUID_2D.md](FLUID_2D.md) (the inputs, the blend, the z blur, z), and
[MONITOR.md](MONITOR.md) (the scale).

## H. The recordings

- **H1.** The flow apps' recordings: every track at the encoder's own quality and keyframes, HEVC in both. Today
  deep_flow records its depth at QP 10 (`DEPTH_QUALITY`, `modules/camera/track_codec.py`): 2.07 MB/s for
  480 × 300, more than its color, and both flow apps record their color at QP 24 (`video_quality`). Both force a
  keyframe every second (`keyframe_interval` 60 in their `settings.py`, 50 in their settings files), and the
  recorder warns at 0 (`Recorder`, its docstring: every picture track shares `keyframe_interval`), because OAK4.md
  has depth come back about 100 mm off after a seek without a color keyframe there; that was found on one merged
  `.mkv` read with one `-ss`. A lossy 8-bit track follows the recorder's `video_codec` (`picture_encode`), so
  low_flow, on H.264, records its color and its masks in H.264, and deep_flow all in HEVC; 12-bit depth is HEVC
  in any case.
  Measured on 2026-12-08, DeepMeasurement 20261203-114356, its depth encoded again on the iGPU, each copy one
  deep_flow `-sim` loop through `depth_velocity_compare --fast` (still 8.5–13 s, move 17–41 s, fast from 27 s):

  | QP | MB/s | Depth vs QP 10, rms | Still z > 0 | Move z, slow → fast (L/s) |
  |----|------|---------------------|-------------|---------------------------|
  | 10 | 2.07 | —                   | 0.81 %      | 0.05 → 0.26               |
  | 18 | 1.42 | 7.3 mm              | 0.88 %      | 0.05 → 0.26               |
  | 24 | 0.73 | 9.7 mm              | 0.80 %      | 0.05 → 0.26               |
  | 30 | 0.37 | 13.2 mm             | 0.86 %      | 0.05 → 0.26               |

  The sensor's own frame-to-frame change is 14.6 mm rms; after the motion z is the same at every QP, inside the
  spread of two `-sim` runs, and no QP shows a pulse at its keyframes. Seeks through `StreamReader` (iGPU, 15 frames
  0 to 242 after a keyframe) land exactly on their frame in color, depth (QP 10 and 30) and confidence, at 50 and at
  the encoder's default of 248; color is 3.6 times smaller at the default (both re-encoded from the recording).
  `scripts/seek_check.py` finds every recorded track of both apps exact ([VIDEO.md](../video/VIDEO.md#seeks)).
  The encoder's default quality is QP 26 (`hevc_qsv` without `-q:v`: I 20, P 26, B 33), between the measured 24
  and 30.
  1. `DEPTH_QUALITY` goes: the depth's header carries no quality, as the confidence's and the masks' do not. Only
     deep_flow records depth (`CameraTrackCodec(depth=True)`), so no other app's recordings change. A header's
     quality is read only by the recorder, so a recording converted after this (`scripts/convert_recording.py`)
     says 0 over depth made at 10, and plays the same.
  2. The recorder's warning at `keyframe_interval` 0 goes, and its docstring's line on the shared interval.
  3. deep_flow and low_flow drop their `keyframe_interval` default from `settings.py`; their settings files
     (deep_flow's `settings.json`, low_flow's `settings.json` and `wave_test.json`) take `keyframe_interval` 0 and
     `video_quality` 0.
  4. low_flow's settings files take `video_codec` HEVC, so every track of both flow apps is on one codec.
  5. The documents: OAK4.md's recording section (the keyframe line, the 100 mm paragraph and its table, with the
     per-track seek result), RECORDING.md (picture tracks sharing `keyframe_interval`), VIDEO.md's Streams (the
     shared keyframe interval), CAMERA.md's depth in a recording (the encoder's quality and its measurement).
  The check: the recording, video and camera tests (`modules/recording`, `modules/video`, `modules/camera`); a
  short recording in each app, read with ffprobe (no `-q:v`, the encoder's keyframes, HEVC on every track) and
  through `scripts/seek_check.py`.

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

- Compare a result only with rows of the same recording, settings and code paths: B1, H1.
- Ask to measure a time again when its pass's code or size changes: C1.
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names: A1, G2, G3, H1.
- Prefer the flow's textbook units: L, L/s, L/s², seconds: G2.
- Remove obsolete pathways instead of leaving parallel legacy ones: G1, H1.
- Keep settings files in sync with code changes: H1.

Not designed yet, so their rules are not named: B2, E1, E2.
