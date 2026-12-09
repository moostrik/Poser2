# The flow's timing

The GPU time of every stage of the 3D flow in deep_flow, pass by pass, and the defaults it sets: the
fluid's grid.
The design of each stage is in [FLOW.md](FLOW.md), [FLUID_3D.md](FLUID_3D.md) and [FLUID_2D.md](FLUID_2D.md);
this document holds their cost. **(deduction)** marks what is inferred
from the numbers.

## The configuration

| What              | Here                                                                                    |
|-------------------|-----------------------------------------------------------------------------------------|
| GPU               | GeForce RTX 4090, 24 GB                                                                 |
| Target            | 60 fps, 16.7 ms a frame                                                                 |
| App               | deep_flow, `launcher.py -app deep_flow -sim -ni -timing 60 -warmup 10`                  |
| Input             | a recording (`-sim`), 1 camera, 50 fps: hands from 15 Nov, standmoves before (not kept) |
| Settings file            | `apps/deep_flow/data/settings/settings.json`, one setting changed per run               |
| Pose              | on: the person detection and RTM pose on TensorRT, on the same GPU                      |
| Segmentation      | off: the mask is the depth's, the RVM model not run                                     |
| Output            | the large layers at 2 × the output, 2160 × 3840; no upscale pass beyond that allocation |
| `v_sync`          | off, so the frame rate shows the headroom                                               |
| Warm-up, duration | 10 s running before the first sample, then 60 s                                         |

Every number is a mean and a p95 in ms over the run. A GPU time is a `GpuTimer` (`modules/gl/debug/gpu_timer.py`),
two GL timestamps around a block, so blocks nest: `GPU fluid` holds its passes, `GPU bridge` its
filters. A timestamp pair is the GPU's wall time between the two, so it includes the CUDA work the
GPU runs in between: the pose's TensorRT kernels share the GPU, and the fluid's passes read longer
with them. The frame is `Render interval`, the time between
two render ticks; its fps is 1000 over its mean.

## The app at head

The whole app's baseline, from capture to swap: on 9 December 2026, commit d15f7902a, the recording
`20261203-114356_DeepMeasurement_v2` on the host (`replay`, the detection, tracking and poses the camera recorded),
the settings file as saved (the velocity's grid 288 × 512 × 64, the density 448 × 800 × 64, the fine density
2160 × 3840 × 24, the particles off, `v_sync` on at 60 Hz), `launcher.py -app deep_flow -sim -ni -timing 60
-warmup 10`, three runs back to back. Each cell is the median of the three runs' values in ms; the last column the
runs' lowest and highest mean. In -sim a latency counts from the recording's stamp as the replay hands it on
([PANEL.md](../panel/PANEL.md)).

| Timer                          | Mean  | p95   | p99   | Means of the runs |
|--------------------------------|-------|-------|-------|-------------------|
| `Render latency`, to the swap  | 28.24 | 36.61 | 39.09 | 27.82 to 28.43    |
| `motion latency`               | 24.78 | 32.82 | 34.37 | 24.45 to 25.05    |
| `video latency`                | 12.16 | 13.76 | 14.45 | 12.15 to 12.16    |
| `depth latency`                | 12.22 | 13.82 | 14.56 | 12.21 to 12.22    |
| `perception_frames latency`    | 14.61 | 16.67 | 17.77 | 14.58 to 14.66    |
| `players latency`              | 24.24 | 28.38 | 29.05 | 24.23 to 24.24    |
| `poses latency`                | 19.71 | 26.74 | 27.41 | 19.71 to 19.71    |
| `Pose smooth latency`          | 22.48 | 28.07 | 28.76 | 22.44 to 22.48    |
| `video interval`               | 20.00 | 20.00 | 20.00 | 20.00 to 20.00    |
| `Render interval`, the tick    | 16.73 | 17.20 | 18.16 | 16.71 to 16.79    |
| `Render update`                | 4.59  | 6.80  | 16.09 | 4.50 to 4.70      |
| `Render draw`                  | 0.83  | 1.35  | 2.80  | 0.82 to 0.85      |
| `GPU fluid`                    | 9.79  | 10.23 | 10.56 | 9.77 to 9.81      |
| `GPU Image Upload`             | 0.51  | 1.24  | 1.99  | 0.50 to 0.52      |
| `Wait upload`                  | 0.60  | 1.60  | 2.14  | 0.59 to 0.61      |

The drops in the 60 s: none in two runs, one in the third (`PosePipeline raw`), a median of 0 at every stage.

## The stages

### The view

The view stage is made once per capture, before the motion; the color, measured here as the view's last pass, is
the color stage's since 18 November, the same shaders after the view, so `GPU view` in the app no longer holds it.
Each pass alone on the measure recording's last of
40 captures (`20261112-125832_measure_v2`, the view 448 × 800, the settings file's view settings), 2026-11-16, the GPU
otherwise idle, the median of 40 runs (`apps/deep_flow/scripts/view_check.py --time`), ms, commit fdf8f8de; the
color at the settings file's `erode` 0 and `feather` 0, which skip their passes, and at 2 and 4 (`--erode 2 --feather 4`):

| Pass                               | `erode` 0, `feather` 0 | `erode` 2, `feather` 4 |
|------------------------------------|------------------------|------------------------|
| the crop, its image and depth      | 0.016                  | 0.016                  |
| the guided filter and threshold    | 0.065                  | 0.065                  |
| the upscale and the fill           | 0.103                  | 0.103                  |
| the fill alone                     | 0.085                  | 0.086                  |
| the color                          | 0.019                  | 0.061                  |
| the view                           | 0.203                  | 0.245                  |

### The advection

At 448 × 800 × 64, the density on the grid:

| `advection`       | advect velocity | density     | the step      | the frame     |
|-------------------|-----------------|-------------|---------------|---------------|
| `SEMI_LAGRANGIAN` | 0.61 / 0.94     | 0.68 / 1.21 | 13.13 / 16.72 | 18.63 / 33.99 |
| `MACCORMACK`      | 1.90 / 5.79     | 2.04 / 5.29 | 14.86 / 21.64 | 17.93 / 25.34 |

MacCormack costs 1.3 ms on the velocity and 1.4 ms on the density, three reads of each field where
the semi-Lagrangian step makes one. The semi-Lagrangian run's frame has CPU stalls in `Render update`
(10.9 ms mean against 5.7), so its frame is no measure of the advection.

### The grid

MacCormack, the density on the grid, `pressure.jacobi.iterations` 40:

| Grid            | Depth, L      | Cells | pressure      | composite   | the step      | the frame             |
|-----------------|---------------|-------|---------------|-------------|---------------|-----------------------|
| 448 × 800 × 64  | 0.14          | 23 M  | 6.74 / 8.09   | 1.16 / 1.45 | 14.86 / 21.64 | 17.93 / 25.34, 56 fps |
| 448 × 800 × 128 | 0.29          | 46 M  | 10.94 / 12.65 | 2.06 / 2.10 | 30.43 / 52.66 | 33.96 / 55.76, 29 fps |
| 320 × 576 × 160 | 0.50          | 29 M  | 8.17 / 9.78   | 2.46 / 2.94 | 20.40 / 29.24 | 23.09 / 32.53, 43 fps |
| 256 × 448 × 128 | 0.50          | 15 M  | 4.40 / 5.91   | 2.44 / 3.53 | 10.68 / 12.09 | 13.29 / 18.50, 75 fps |

The box's depth is `depth` / `width`, the cells being cubic. 256 × 448 × 128 is the one grid that holds
60 fps, and it is 0.5 L deep where the settings file's is 0.14.

## Measured

Each change against the code before it, three runs back to back (`trial_runs.py`, the settings file with the
density on the grid unless the row says otherwise): the pass before, with the change, before again. The
noise is the two befores' difference; a change counts as faster when it beats both by 2.5 times that.
The harness's check is `fluid_compare.py` on stillslowfast (gone), its water numbers and four saved outputs
against the code before.

| #   | Change                                                                               | Pass, ms mean                      | Before | Change | Before again | Noise | Faster | Harness and picture      | Kept as     |
|-----|--------------------------------------------------------------------------------------|------------------------------------|--------|--------|--------------|-------|--------|--------------------------|-------------|
| 1   | the temperature cleared once                                                         | advect temperature                 | 0.32   | 0.00   | 0.30         | 0.02  | yes    | the same; 0 of 255 apart | replacement |
|     |                                                                                      | inject                             | 0.66   | 0.52   | 0.66         | 0.00  | yes    |                          |             |
| 2   | the composite's empty blocks skipped, by a volume of each 8³ block's largest density | composite, with the occupancy pass | 2.46   | 3.49   | 2.45         | 0.01  | no     | the same; 1 of 255 apart | dropped     |
| 3   | 8 × 8 × 4 workgroups on the 13 stencil passes                                        | the step                           | 10.30  | 10.09  | 10.33        | 0.03  | yes    | the same; 0 of 255 apart | replacement |
|     |                                                                                      | advect velocity                    | 0.82   | 0.78   | 0.81         | 0.01  | yes    |                          |             |
|     |                                                                                      | vorticity                          | 1.25   | 1.22   | 1.26         | 0.01  | yes    |                          |             |
|     |                                                                                      | inject                             | 0.49   | 0.41   | 0.47         | 0.02  | yes    |                          |             |
|     |                                                                                      | dampen                             | 0.36   | 0.34   | 0.35         | 0.01  | no     |                          |             |
|     |                                                                                      | density                            | 1.11   | 1.15   | 1.15         | 0.04  | no     |                          |             |

| 4   | MacCormack in one dispatch                                                             |                                                        |             |            |             |            |                                         |                                                                        | not built            |
| 5   | the confinement force added in its own pass; the dampen in the velocity's advection    | the step                                               | 9.93        | 9.42       | 10.02       | 0.09       | yes                                     | the same, as a 0.006% change of `vorticity`                            | replacement          |
|     |                                                                                        | vorticity                                              | 1.20        | 0.92       | 1.21        | 0.01       | yes                                     |                                                                        |                      |
|     |                                                                                        | dampen, then advect velocity                           | 0.33 + 0.78 | 0.81       | 0.33 + 0.78 | 0.00       | yes                                     |                                                                        |                      |
| 6   | `pressure.solver` `SOR`, 10 sweeps at 1.8, an option                                   | the step, harness                                      | 8.74        | 8.85       |             |            | no                                      | the water 1.23 of the body, was 0.90                                   | option               |
| 7   | `pressure.solver` `MULTIGRID`, 1 cycle, an option and the settings file's                     | pressure                                               | 4.07        | 2.56       | 4.12        | 0.05       | yes                                     | the water 1.36 of the body, was 0.90; the coast 0.10 s, was 0.94       | option, the settings file's |
|     |                                                                                        | the step                                               | 9.31        | 7.77       | 9.41        | 0.10       | yes                                     |                                                                        |                      |
|     |                                                                                        | the frame                                              | 12.23       | 10.24      | 12.17       | 0.06       | yes                                     |                                                                        |                      |
| 9   | the blobs drawn to 2.5 sigma, the gaussian scaled by its share inside                  | particles draw, 100 k blobs                            | 1.64, 2.15  | 0.96, 0.96 | 1.40, 1.38  | 0.24, 0.77 | not by the rule; below all four befores | 0.1 to 0.5 of 255 in the mean, 2% of pixels over 4 at the blobs' edges | replacement          |
|     |                                                                                        | the harness's step                                     | 16.08       | 12.97      |             |            | yes                                     |                                                                        |                      |
| 10  | the draw and the advection over the ring's filled slots, by indirect commands          | particles draw, the settings file's 1 M streaks at `rate` 0.1 | 1.33        | 1.12       | 1.41        | 0.08       | yes                                     | the same; 0 of 255 apart                                               | replacement          |
|     |                                                                                        | particles draw, 2 M points at `rate` 20                | 2.75        | 2.54       | 2.55        | 0.20       | no: the ring is full                    |                                                                        |                      |
| 11  | `overlap` `WEIGHTED`, weighted blended order-independent transparency, an option       | particles draw, 2 M points                             | 2.98        | 1.32       | 2.68        | 0.30       | yes                                     | 0.25 of 255 in the mean against `OCCLUDED`                             | option               |
|     |                                                                                        | particles march                                        | 0.40        | 0.21       | 0.41        | 0.01       | yes                                     |                                                                        |                      |
|     |                                                                                        | the step                                               | 8.77        | 6.41       | 8.47        | 0.30       | yes                                     |                                                                        |                      |
| 12  | one-pixel points rasterized in compute, a half-float vector atomic add into the slices | particles draw, 2 M points                             | 2.70        | 3.14       | 2.73        | 0.03       | no: slower                              | 0.1 to 0.5 of 255 in the mean                                          | dropped              |
| 13  | the surface's filter, a run of 256 pixels read once into shared memory                 | particles march, 100 k spheres                         | 0.70        | 0.89       | 0.70        | 0.00       | no: slower                              | 0.1 to 1.1 of 255 in the mean                                          | dropped              |
| 14  | the ring sorted by Morton order                                                        |                                                        |             |            |             |            |                                         |                                                                        | not built            |

The settings file without the programme (`cac62f39`, Jacobi, the settings file's 1 M streaks occluded) against the
settings file with it (the multigrid, every kept change), three runs, before, now, before:

| Timer                        | Before                | Now                   | Before again          |
|------------------------------|-----------------------|-----------------------|-----------------------|
| `GPU fluid`, the step        | 8.92 / 11.37          | 6.55 / 8.09           | 10.04 / 13.16         |
| pressure                     | 4.06                  | 2.60                  | 4.27                  |
| vorticity                    | 1.25                  | 0.98                  | 1.24                  |
| dampen                       | 0.36                  | in advection          | 0.34                  |
| advect temperature           | 0.25                  | 0.00                  | 0.23                  |
| inject                       | 0.43                  | 0.26                  | 0.44                  |
| particles draw               | 1.63                  | 1.48                  | 2.57                  |
| the frame, `Render interval` | 11.80 / 17.95, 85 fps | 8.73 / 10.82, 115 fps | 12.88 / 17.53, 78 fps |

Item 10 gives back nothing once the ring is full. Each look at its budget with every slot alive, `rate`
20 and 50 (the ring full at both: 50 is no slower), the multigrid, three runs each:

| Look, the ring full     | particles draw, ms mean, three runs | march     | the frame, ms |
|-------------------------|-------------------------------------|-----------|---------------|
| 2 M `POINTS`, occluded  | 2.79, 2.20, 2.67                    | 0.39–0.40 | 11.2–12.7     |
| 1 M `STREAKS`, occluded | 1.02, 3.59, 6.16; 3.02, 3.45, 1.84  | 0.35–0.40 | 9.6–14.9      |
| 100 k `BLOBS`, occluded | 0.98, 0.99, 1.33                    | 0.41–0.43 | 9.4–9.8       |
| 100 k `SURFACE`         | 0.85, 0.88, 0.85                    | 0.70–0.74 | 9.6–9.7       |

The streaks' draw is their length, the water's speed × the step, so it moves with the motion: from 1.0 to
6.2 ms over six runs, one with a p95 of 45 ms. Since the multigrid the water runs faster round the body,
and the streaks are longer with it **(deduction)**.

Item 2 is slower in both forms, one thread a block (3.84 ms) and one workgroup a block (3.49): on the
recording the density fills most blocks, so the skip saves little and its pass and branch cost more. The
march stops where the transmittance is under 0.004 in every channel, the output's precision; what it saves
follows how much of the view is opaque, and is not measured.

Item 4 is not built: the correction reads the predictor at the forward-traced point, between other cells,
so one dispatch would trace eight predictors a cell to get it, more than the scratch volume's write and read
it saves.

Item 5 changes the rounding, not the step: the force is added in float, not held as a half float in a force
volume. The fluid is chaotic on the recording, so any change at the rounding's size grows into a different
picture: the unfused code against itself with `vorticity` 1.6901 for 1.69 differs as much (5 to 11 of 255 in
the mean, half the pixels over 4) and its harness numbers as much (the water over the body 0.89 and 0.90, the
stop 0.095 and 0.100). So the picture check holds a change to exactly the same arithmetic, and a change of
rounding to these numbers within that spread. The memory a step, per cell: the confinement 32 bytes written
and read against 48 unfused, with no dampen's 16 (a force volume's write 8, the add's 24 and the dampen's 16,
against the fused pass's 16): 0.47 GB a step less at 256 × 448 × 128, and no force volume's 0.12 GB. The monitor
has no `vorticity_force` port.

Items 6 and 7 change the physics: a better solve leaves the water less compressible, so the body's push
has to go round it, faster (1.23 and 1.36 of the body against Jacobi's 0.90), and the water stops with the
body (the coast 0.10 s against 0.94). Jacobi's 40 iterations leave a residual of 0.37 of the divergence, so
part of the push is compression the next steps relax. The solve's accuracy, the time each takes and why
SOR is no faster are in [FLUID_3D.md](FLUID_3D.md#the-pressure).

Item 9 misses the rule in the app, where the pose's load moves the befores by 0.24 and 0.77 ms over two
sets of runs, but the change comes in under all four befores both times (0.96 ms), and the harness, with no
pose on the GPU, gives the step 13.0 ms against 16.1 (p95 21 against 29): the fill is 25 σ² a blob against 36.
A replacement on that, the exception to the rule.

Item 11 draws into three 4K targets in one pass where `OCCLUDED` draws into 16 layered slices, clears them
(1 GB) and marches them: the draw halves and the march halves. Its order is a weight by depth, not the
slices', so where the density is thick and near density should hide far density it differs; on the recording's
thin density it is 0.25 of 255 from the slices. An option, the settings file keeps `OCCLUDED`.

Item 12 is slower: the draw's time is not the rasterizer's setup of 2 M points but the 16 slices' clear
and the sum into them, which the atomics make no cheaper, for the streaks as for the points. `WEIGHTED`
(item 11) is what removes the slices.

Item 13 is slower in its cheap form, the texture's cache already serving the filter's reads; the
narrow-range filter and the narrow band are not built: the surface's whole filter and shade take 0.7 ms
at its budget of 100 k, so the most either could give back is a fraction of that, and the narrow-range
filter is a different look, a choice for the eye.

Item 14 is not built: the advection it would speed takes 0.33 ms at 2 M points and 0.05 at the blobs'
and the surface's 100 k, under what a GPU sort of 2 M keys costs itself, and a sorted ring needs the fade
by each particle's age, not its slot.

## The staggered velocity

The velocity on the cells' faces ([FLUID_3D.md](FLUID_3D.md#the-staggered-velocity)) against the centered one
(`28655856`), deep_flow's settings file, in the app (`trial_runs.py`, standmoves (gone), the pose on), ms mean, two runs each
within 0.03:

| Pass                     | Centered | Faces | Faces, three R16F |
|--------------------------|----------|-------|-------------------|
| advect velocity          | 0.18     | 0.35  | 0.46              |
| pressure                 | 1.80     | 1.61  |                   |
| density                  | 1.48     | 1.59  |                   |
| faces to centers         |          | 0.16  | 0.24              |
| the step                 | 4.44     | 4.61  |                   |
| viscosity, 20 iterations | 1.16     | 0.95  | 4.88              |

The viscosity works out each face's weights (the walls', the slip's, the obstacles') once a dispatch;
worked out for every face they cost more than the iterations (3.6 to 4.0 ms), so only the faces next to a
wall or an obstacle do, the rest summing their six neighbors plainly, and the test whether a face is held
reads all three components at once.

With the multigrid's coarsest level in one dispatch and its residual fused into the restriction
([FLUID_3D.md](FLUID_3D.md#the-pressure)) the step is 4.40 ms, the pressure 1.44.

## Workgroup shapes

Seven shapes swept over the fluid's 14 compute passes (`fluid_pass_check.py`, each pass alone), at the settings file's
288 × 512 × 64 and at depth 144 and 256. 8 × 8 × 4 is the best or tied for the stencil passes and the velocity's
advection at depth 64. The density injections take 8 × 8 × 8, at every depth:

| Pass                          | Shape     | Depth 64      | Depth 144     | Depth 256     |
|-------------------------------|-----------|---------------|---------------|---------------|
| the density injections (each) | 8 × 8 × 8 | 0.393 → 0.330 | 0.386 → 0.321 | 0.322 → 0.302 |

An injection's threads mostly read the bridge's image at their x, y and stop; a group 8 layers deep shares that
read 8 ways. The field advection measured about 3.5% faster at 8 × 4 × 8 (the density with its 4K amount
0.991 → 0.955 ms), with no reason that follows from what it does, so it stays at 8 × 8 × 4. At depth 144 and 256 the stencils lean toward deeper groups too, the pressure 3.15 → 3.01 ms
(8 × 8 × 8) and 4.98 → 4.75 (4 × 8 × 8), about twice a pass's spread between runs at those sizes, while at
depth 64 the finest smoothing is 7% slower at 8 × 8 × 8; a grid of 144 or deeper wants the pressure's shaders
measured again.

## The motion and the bridge

Each pass alone on the stillslowfast (gone) frames (`motion_bridge_pass_check.py`, 448 × 800, 4 levels, window 3), two
runs each:

| Change                                                               | Before   | After    | The result                        |
|----------------------------------------------------------------------|----------|----------|-----------------------------------|
| the x/y solve: the current frame and the depth a 16 × 16 tile shares | 0.277 ms | 0.136 ms | read at the texels' exact centers |
| the depth velocity: the track and its catch-up in one pass           | 0.058    | 0.042    | the same to the bit               |

The motion whole takes 0.20 ms against 0.35 with each pixel reading its 7 × 7 window from the texture, ten reads
a sample. A fragment shader reads at the rasterizer's interpolated coordinates, a little off the texel centers,
so against it one solve differs on 30% of its values by up to 3e-4 uv, and with exact centers on both by 8e-5,
the floats' last bits the solve amplifies. Not worth a pass of their own: the bandpass's four parts in one pass
(0.117 ms against 0.140), and the lowpass's advect fused into its trail, at most 0.005 ms of its 0.076 (its blur,
4 steps of 2 passes, is 0.064).

### The bridges on one ABC

deep_flow's bridge before and after its Python moved onto the `Bridge` both bridges share (low_flow's C1), a
time, 19 November, commits 9bba4317 and the C1 commit, the hands recording, the settings file, one run each, back to back,
about 2990 steps, mean / p95 ms **(seen)**:

| Timer               | Before        | After         |
|---------------------|---------------|---------------|
| GPU bridge lowpass  | 0.049 / 0.050 | 0.048 / 0.050 |
| GPU bridge bandpass | 0.133 / 0.139 | 0.134 / 0.140 |
| GPU bridge mix      | 0.082 / 0.093 | 0.082 / 0.093 |
| GPU bridge          | 0.351 / 0.286 | 0.360 / 0.286 |

The kernels and their order are unchanged; on one synthetic input the outputs are bit-equal before and after
**(seen)**. The bridge's mean above its p95 is a few long frames **(deduction)**.

### The body at its own depth

The z positions and the passes they ride in ([BRIDGE_3D.md](BRIDGE_3D.md#the-z-positions)), each pass alone on the
stillslowfast (gone) frames as above, the second of two runs, deep_flow's settings file with the lowpass's `blur` at 0.081:

| Step                                                         | lowpass | with its rate | bandpass | with its accelerations | the bridge whole | motion whole |
|--------------------------------------------------------------|---------|---------------|----------|------------------------|------------------|--------------|
| before: blur 4 px × 4 steps of 2 passes, no z positions       | 0.075   | 0.141         | 0.144    | 0.177                  | 0.297            | 0.199        |
| the textbook blur, one compute dispatch (`LowpassBlur`)       | 0.047   | 0.077         | 0.147    | 0.178                  | 0.266            |              |
| the z positions: the lowpass's step in one dispatch, the bandpass's trails in one, the mixes | 0.066 | 0.090 | 0.150 | 0.180          | 0.295            | 0.205        |
| the bandpass's changes in two dispatches                     | 0.066   | 0.089         | 0.110    | 0.119                  | 0.258            | 0.204        |

The blur: 8 fragment passes per texture become one dispatch for the trail and its rate together, both
directions in a shared-memory tile. The z positions add the lowpass's RG32F position to its step and blur,
the bandpass's two to its trail dispatch, the motion's one pass and a mix pass per velocity and acceleration
output. The bandpass's changes: a change and a direction pass for each of the four parts, the whole change's
and the accelerations' sums (about 13 passes, each reading the fast and the slow trail again) become two
dispatches, the parts' sizes the same to the bit and their velocities within half float's step (the old
direction pass read the size back from R16F). Not fused: the motion's z position and the mixes' z positions
stay passes of their own, as one framebuffer writing two of `modules.gl`'s FBOs would need attachments it
does not have.

The fluid with the z positions against the same run without them (`fluid_compare.py`, a `flat` side), its
step's GPU time, mean / p95, ms:

| Clip          | without (`flat`) | with          |
|---------------|------------------|---------------|
| stillslowfast | 9.52 / 10.80     | 9.86 / 11.11  |
| standmoves    | 7.12 / 10.37     | 7.18 / 10.39  |

The density injects a column a thread, the source and its z position read once, then only the cells the
z blur reaches; the drag and the body force read the z position at each face. The fluid's step varies by
2 ms between runs of the same code on this harness, so only a side against a side in one run compares.

### The confinements

The vorticity pass alone (`fluid_pass_check.py`), deep_flow's settings file, ms, the median of 40, its floor 0.529:

| Confinements running                           | One (before) | Up to three, each curl in one pass, the forces summed in one |
|------------------------------------------------|--------------|--------------------------------------------------------------|
| one at 0.1 L (the settings file; 2 and 3 off)         | 0.515        | 0.521                                                        |
| one at 0.006 L                                 | 0.552        | 0.557                                                        |
| 0.1 and 0.006 L                                |              | 0.868                                                        |
| 0.1, 0.006 and 0.025 L                         |              | 1.200                                                        |

Each confinement more reads six velocities a cell in the curl's pass, writes its curl volume, and reads seven
curl texels a cell in the force's: about +0.34 ms each, none while it is off. `confinement_check.py`: the third
alone gives the first's water to the bit, and three summing to one strength the same water as one.

Not kept: the force added straight onto the faces, each workgroup computing its cells' and one more cell's
force into shared memory, no force volume written and read back: 0.537 ms with one, 0.921 with two. The
border's forces, computed again by every workgroup (405 for 256 faces' cells), cost more than the force
volume's round trip saves.

## The density's own advection

`density.advection` apart from the velocity's, deep_flow's settings file (288 × 512 × 64 cells, the 4K amount
2160 × 3840 × 24, `fine_density.sample` MIDDLE): the density's pass alone (`fluid_pass_check.py`), and on
stillslowfast (gone) at 2160 × 3840 the composited output's sharpness, its luminance's gradient mean and p99 over
the lit pixels, at four steps of the loop (`fluid_compare.py --save`):

| `density.advection` | density pass, ms | the fluid's step, ms mean / p95 | gradient mean | gradient p99 |
|---------------------|------------------|---------------------------------|---------------|--------------|
| `SEMI_LAGRANGIAN`   | 1.37             | 9.22 / 11.27                    | 4.9 to 7.5    | 32 to 37     |
| `MACCORMACK`        | 4.07             | 12.60 / 15.60                   | 6.9 to 11.1   | 57 to 72     |

MacCormack's edges are half again to twice as sharp; close up its sharper patches show blocky squares and
speckle where the limiter clamps **(deduction from the picture)**.

## The box as deep as it is wide

`depth_check.py` on stillslowfast (gone)'s fast half, deep_flow's settings file (288 × 512 × 64 cells), the body's own z
off (its share 0) so what shows is xy turned into z; `isotropy_check.py` for the swirls:

| The box                                  | water z / xy | divergence after the projection, /s | the step, ms mean / p95 |
|------------------------------------------|--------------|--------------------------------------|-------------------------|
| 0.22 L deep, cubic cells                 | 0.28         | 0.014                                | 7.30 / 8.91             |
| as deep as wide (`depth_ratio` 1)        | 0.43         | 0.0015                               | 7.26 / 8.92             |
| as deep as wide, `z_blur` 0.2            | 0.46         | 0.009                                | 7.45 / 8.97             |

The thin box's close walls hold z back: with room the water turns more into z, at any `z_blur`, so the turn
is the injection's, a flat sheet that the water flows around over its faces **(deduction)**, not the box's.
At `depth_ratio` 1 a swirl in the depth plane, 0.1 L in radius, stays round (its aspect 1.00 after 2 s)
and keeps 0.88 of its speed, one in the image plane 0.84. The body's z from the bridge is 5.8 times its xy on
this recording, where the player moves mostly sideways: depth noise **(deduction)**; the motion's `z_gain`
sets its share. The pressure pass at the settings file 1.22 ms with the
multigrid's semi-coarsened levels, against 1.04 in the thin box's cubic cells.

## The light and the composite

`fluid_pass_check.py` and the same passes alone with a swinging body's density, at deep_flow's settings file
(288 × 512 × 64 cells, the 4K amount's 2160 × 3840 × 16, the light grid `FULL`), ms:

| The look                                               | light | composite | sum  |
|--------------------------------------------------------|-------|-----------|------|
| the light off                                          | 0     | 0.65      | 0.65 |
| a lamp at a quarter grid, marched (before)             | 0.09  | 0.74      | 0.83 |
| the settings file's sun, rays, caustics, octaves, powder, sky | 0.55  | 1.41      | 1.96 |
| the light per layer (`LayerLight3D`)                   | 0.56  | 1.32      | 1.88 |
| the sweep stored sheared, only the layers in the box   | 0.31  | 1.32      | 1.64 |
| the sky's light in the light on the dye                | 0.30  | 1.13      | 1.43 |

The picture stays the same over the changes: on stillslowfast (gone) at 2160 × 3840, against the third row, the
8-bit outputs at four steps differ by 0.01 to 0.05 on average, their p99 1.

| Part of the look      | its cost, light + composite |
|-----------------------|-----------------------------|
| the rays              | 0.24                        |
| the caustics          | 0.12                        |
| the sky fill          | 0.04                        |
| octaves, powder, phase| under 0.01                  |

The sun's sweep against the march from every cell it replaces, on the same grid, three suns, the density
alone: the march 1.1 to 2.7 ms, the sweep 0.13 to 0.16; the transmittance's mean the same to 0.001. A lamp
stays marched: at `FULL` it costs 3.3 ms, so a lamp takes `HALF` or `QUARTER`.

What the sweep and the rays do not do, and why: the rays' fog as a power of one sub-step's instead of two
`exp`s a sub-step is no faster (0.163 against 0.166 ms); a sweep that writes the one cell a line passes takes
0.17 ms and draws stripes across the lit density; mixing four lines through shared memory takes 0.33 to 0.39.

## The density at the output's 4K

The fine density ([FLUID_3D.md](FLUID_3D.md#the-densitys-detail)): the amount at 2160 × 3840 ×
`fine_density.depth`, the color the density's on the fluid's grid, `fine_density.sample` `AVERAGE`; the fluid at 448 × 800, the settings file's
other settings, the pose on, one 60 s run each after 10 s. Semi-Lagrangian, with the depth scale and the dampen
at 3 L/s:

| Fluid layers | Density layers | The step      | pressure    | density      | composite   | The frame             |
|--------------|----------------|---------------|-------------|--------------|-------------|-----------------------|
| 16           | 16             | 3.70 / 4.67   | 0.98 / 1.41 | 1.29 / 1.74  | 0.92 / 1.32 | 6.58 / 8.46, 152 fps  |
| 16           | 8              | 2.69 / 3.53   | 0.96 / 1.40 | 0.78 / 1.17  | 0.48 / 0.78 | 5.51 / 7.86, 181 fps  |
| 32           | 32             | 6.96 / 8.68   | 1.87 / 2.38 | 2.48 / 3.34  | 1.65 / 2.65 | 11.38 / 15.03, 88 fps |
| 32           | 16             | 5.74 / 7.43   | 2.25 / 3.24 | 1.61 / 2.43  | 0.80 / 1.21 | 9.05 / 11.49, 110 fps |
| 48           | 48             | 11.84 / 17.45 | 3.35 / 4.82 | 4.56 / 10.46 | 2.31 / 3.60 | 19.26 / 31.62, 52 fps |
| 48           | 24             | 9.50 / 12.31  | 4.12 / 5.75 | 2.41 / 3.89  | 1.24 / 2.05 | 15.11 / 24.46, 66 fps |
| 48           | 16             | 7.83 / 9.55   | 3.74 / 4.60 | 1.83 / 2.65  | 0.81 / 1.33 | 11.90 / 18.88, 84 fps |
| 64           | 64             | 14.60 / 18.22 | 4.63 / 6.25 | 5.29 / 7.83  | 2.81 / 3.39 | 20.90 / 25.78, 48 fps |
| 64           | 32             | 11.60 / 12.97 | 5.25 / 6.49 | 2.95 / 4.20  | 1.42 / 1.75 | 15.99 / 18.31, 63 fps |
| 64           | 16             | 9.77 / 11.22  | 5.05 / 6.46 | 1.90 / 2.70  | 0.93 / 1.86 | 13.74 / 16.92, 73 fps |

Within 60 fps: up to 32 fluid layers with the density at 32, 48 with it at 24 or 16, 64 at 32 or 16. From 48 fluid
layers up the pressure solve is the largest pass (3.7–5.3 ms). The density's
4K × 16 costs 1.3 ms to carry and 0.9 to march, under a quarter of a 16-layer look's 2 GB a step. MacCormack
on the 4K density, timed without the depth scale, takes 9.1 ms a frame at 16 and 16 and is over the budget
from 32 fluid layers up; its cost is in [FLOW_PLAN.md's Parked](FLOW_PLAN.md#parked).
