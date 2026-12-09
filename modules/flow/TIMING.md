# The flow's timing

The GPU time of every stage of the 3D flow in deep_flow, pass by pass, and the defaults it sets: the
fluid's grid and the particles' count; and the 2D flow's chain in low_flow ([The 2D flow](#the-2d-flow)).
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
with them ([The pose's share](#the-poses-share)). The frame is `Render interval`, the time between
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

On 19 November, a time, at the settings file as saved (commit c796999b, the hands recording, the pose model running,
one run), the settings file's viscosity on (0.001) since 16 November. On 16 November, a time, at the settings file as saved (commit fdf8f8de, the hands recording
`20261112-124918_hands_v2`, the pose model running, one run): the view with its fill, the motion without the
depth mask. On 15 November, the same recording and grid at commit 802de71c: the velocity's grid
288 × 512 × 64, the density 448 × 800 × 64 with the fine density at 2160 × 3840 × 24, MacCormack. Beside
them, from 7 November, the settings file then, its grid
448 × 800 × 64 with the density on the grid, and the default this document set, 256 × 448 × 128:

| Stage                     | Timer                          | 19 Nov                | 16 Nov                | 15 Nov                | 7 Nov, 448 × 800 × 64 | 7 Nov, 256 × 448 × 128 |
|---------------------------|--------------------------------|-----------------------|-----------------------|-----------------------|-----------------------|------------------------|
| image upload              | `GPU Image Upload`             | 3.63 / 17.36          | 4.80 / 19.61          | 4.62 / 18.52          |                       |                        |
| view                      | `GPU view`                     | 0.19 / 0.19           | 0.21 / 0.21           | 0.09 / 0.09           |                       |                        |
| motion                    | `GPU motion`                   | 0.30 / 0.19           | 0.29 / 0.19           | 0.30 / 0.19           | 0.40 / 0.63           | 0.43 / 0.65            |
| bridge, lowpass           | `GPU bridge lowpass`           | 0.05 / 0.05           | 0.05 / 0.05           | 0.05 / 0.05           | 0.08 / 0.08           | 0.09 / 0.08            |
| bridge, bandpass          | `GPU bridge bandpass`          | 0.13 / 0.14           | 0.13 / 0.13           | 0.12 / 0.12           | 0.39 / 0.71           |                        |
| bridge, the mixes         | `GPU bridge mix`               | 0.09 / 0.09           | 0.10 / 0.11           | 0.09 / 0.11           | 0.07 / 0.06           | 0.07 / 0.06            |
| bridge                    | `GPU bridge`                   | 0.48 / 0.29           | 0.30 / 0.32           | 0.29 / 0.31           |                       |                        |
| fluid, inject             | `GPU fluid inject`             | 0.96 / 1.28           | 1.14 / 1.54           | 0.71 / 1.05           | 0.96 / 1.34           | 0.30 / 0.55            |
| fluid, dampen             | `GPU fluid dampen`             |                       |                       |                       | 0.52 / 0.83           | 0.35 / 0.60            |
| fluid, advect velocity    | `GPU fluid advect velocity`    | 0.32 / 0.71           | 0.29 / 0.44           | 0.29 / 0.47           | 1.90 / 5.79           | 0.86 / 1.21            |
| fluid, viscosity          | `GPU fluid viscosity`          | 1.22 / 1.50           | 0                     | 0                     | 0                     | 0                      |
| fluid, vorticity          | `GPU fluid vorticity`          | 0.74 / 0.99           | 0.82 / 1.16           | 0.86 / 1.30           | 2.00 / 2.64           | 1.28 / 1.59            |
| fluid, buoyancy           | `GPU fluid buoyancy`           | 0.34 / 0.54           | 0                     | 0                     | 0                     | 0                      |
| fluid, pressure           | `GPU fluid pressure`           | 1.42 / 1.83           | 1.48 / 2.19           | 1.49 / 2.17           | 6.74 / 8.09           | 4.40 / 5.91            |
| fluid, faces to centers   | `GPU fluid faces to centers`   | 0.14 / 0.26           | 0.16 / 0.34           | 0.13 / 0.14           |                       |                        |
| fluid, advect temperature | `GPU fluid advect temperature` | 0                     | 0                     | 0                     | 0.45 / 0.86           | 0.23 / 0.23            |
| fluid, density            | `GPU fluid density`            | 5.57 / 8.78           | 5.70 / 7.58           | 5.67 / 7.59           | 2.04 / 5.29           | 1.10 / 1.76            |
| fluid, light              | `GPU fluid light`              | 0                     | 0                     | 0                     |                       |                        |
| fluid, composite          | `GPU fluid composite`          | 1.28 / 1.52           | 1.21 / 1.69           | 1.19 / 1.60           | 1.16 / 1.45           | 2.44 / 3.53            |
| fluid, the step           | `GPU fluid`                    | 11.08 / 14.79         | 9.71 / 12.06          | 9.67 / 12.07          | 14.86 / 21.64         | 10.68 / 12.09          |
| the frame                 | `Render interval`              | 14.25 / 30.79, 70 fps | 12.36 / 22.56, 81 fps | 12.22 / 22.91, 82 fps | 17.93 / 25.34, 56 fps | 13.29 / 18.50, 75 fps  |

On 19 November the step's 11.08 against 9.71 is the viscosity's 1.22 and the buoyancy timer's 0.34; without them
it is 9.5, its other passes as on 16 November. The buoyancy timer reads 0.34 at the settings file's `buoyancy` 0: its
`density.sink` 1 runs the pass (the code: `Fluid3D._apply_buoyancy`), the pass then in two dispatches. The pose model (`Pose Detection`) takes 27.88 / 41.78 in this run, 19.5 to 20.4 / 32.6 in four
deep_flow runs the same morning at the same settings file; no code it runs changed between them, so the GPU it shares
with the fluid **(deduction)**.

On 15 November the bandpass runs at the settings file; on 7 November it ran only while a mix took one of its
readings, so its row then is from a run with `acceleration` taking `change`, `start`, `bow`,
`stop` and `wake` at 1. The image upload's timer spans the CUDA work between its timestamps, so its p95
holds the pose model's; the motion's p95 under its mean is a mean pulled up by a few long frames (max
10 ms). The viscosity is 0, and the buoyancy and the light are off in the settings file, so they skip their
dispatches. With the buoyancy on, each pass alone (`fluid_pass_check.py`, a time, 18 November, commit 1b60f186,
the settings file's 288 × 512 × 64, the median of 40), the temperature's advection after the projection takes 0.082 ms
and the buoyancy 0.152; in one pass (19 November, commit 71d7dd9d, the same run), 0.114. Carried as the density is (18 November, the density's `advection` MacCormack, as in the
settings file), the temperature's advection takes 0.222 ms. On 15 November the density is the step's largest pass, the fine density's 2160 × 3840 × 24
among it; the pressure, multigrid since, is a quarter of what its 40 Jacobi iterations took on
7 November. The composite marches one step per layer over the 2160 × 3840 output, so it grows with
`layers`, not with the grid's x and y. On 16 November the view takes 0.21 ms against 0.09, its fill
0.09 of it ([The view](#the-view)); the motion is the same without the depth mask; the inject's 1.14 against
0.71 is not looked into.

The view and the motion run once per capture, 50 a second on the hands recording (44 on the standmoves ([gone](FLOW.md#recordings-gone))
recording on 7 November); every other stage runs every frame.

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

### The pose's share

The same run, 448 × 800 × 64, with the pose on and off (`pose.pose.enabled`):

| Pose | advect velocity | vorticity   | pressure    | density     | the step      | the frame             |
|------|-----------------|-------------|-------------|-------------|---------------|-----------------------|
| on   | 1.90 / 5.79     | 2.00 / 2.64 | 6.74 / 8.09 | 2.04 / 5.29 | 14.86 / 21.64 | 17.93 / 25.34, 56 fps |
| off  | 0.56 / 0.82     | 0.62 / 0.62 | 4.95 / 5.51 | 0.42 / 0.42 | 8.21 / 8.98   | 9.81 / 10.68, 102 fps |

Without the pose the step takes 8.2 ms: the 6.6 ms between the two is the TensorRT kernels the GPU
runs between the fluid's passes, the person detection's 34 ms and the RTM pose's 14 ms of CPU-side
inference a cycle **(deduction)**. The budget is the app's, so every other table is with the pose on. The
pose's load varies by 1 to 1.5 ms of the step between two runs of one configuration, as the person detection's
rate is not fixed, so a change is judged by runs back to back.

## The particles

`particles.enabled`: the density's advection is the particles' (`GPU particles advect`, in
`GPU fluid density`), and the composite their draw and march (`GPU particles draw`,
`GPU particles march`, in `GPU fluid composite`). The emission is `GPU particles emit`, under 0.2 ms
in every run. `rate` 20 and the other particle settings at their defaults; the ring full.

At the field defaults, 32 M particles, on 448 × 800 × 64:

| `draw`, `overlap`   | advect      | draw              | march       | the frame                |
|---------------------|-------------|-------------------|-------------|--------------------------|
| `POINTS`, occluded  | 4.01 / 5.80 | 20.51 / 38.21     | 0.42 / 0.57 | 41.12 / 62.57, 24 fps    |
| `POINTS`, additive  | 4.31 / 6.49 | 5.15 / 6.65       | 0.08 / 0.11 | 24.47 / 29.25, 41 fps    |
| `STREAKS`, occluded | 4.44 / 5.62 | 275.40 / 625.40   | 1.03 / 1.27 | 295.42 / 646.63, 3 fps   |
| `BLOBS`, occluded   | 3.90 / 6.05 | 522.33 / 916.49   | 1.07 / 1.27 | 541.36 / 936.39, 2 fps   |
| `SURFACE`           | 2.48 / 3.55 | 1092.27 / 1569.24 | 1.15 / 1.37 | 1111.00 / 1589.10, 1 fps |

On 256 × 448 × 128, by count:

| `draw`, `overlap`   | Count | advect      | draw         | march       | the frame              |
|---------------------|-------|-------------|--------------|-------------|------------------------|
| the grid's density  |       | 1.10 / 1.76 | 2.44 / 3.53  |             | 13.29 / 18.50, 75 fps  |
| `POINTS`, occluded  | 8 M   | 1.37 / 2.15 | 9.97 / 13.46 | 0.46 / 0.67 | 21.27 / 25.36, 47 fps  |
| `POINTS`, occluded  | 2 M   | 0.28 / 0.52 | 1.07 / 2.26  | 0.41 / 0.91 | 11.20 / 17.65, 89 fps  |
| `POINTS`, additive  | 16 M  | 3.09 / 4.66 | 2.91 / 4.05  | 0.13 / 0.25 | 15.59 / 18.34, 64 fps  |
| `STREAKS`, occluded | 1 M   | 0.14 / 0.15 | 0.35 / 0.81  | 0.33 / 0.66 | 10.04 / 12.00, 100 fps |
| `STREAKS`, occluded | 250 k | 0.07 / 0.20 | 0.53 / 1.94  | 0.28 / 0.46 | 10.23 / 17.81, 98 fps  |
| `BLOBS`, occluded   | 500 k | 0.10 / 0.32 | 6.48 / 30.19 | 0.37 / 0.63 | 16.53 / 40.48, 60 fps  |
| `BLOBS`, occluded   | 100 k | 0.07 / 0.31 | 1.33 / 9.04  | 0.32 / 0.61 | 10.95 / 20.24, 91 fps  |
| `SURFACE`           | 250 k | 0.07 / 0.09 | 4.27 / 27.05 | 0.89 / 1.59 | 14.79 / 38.38, 68 fps  |
| `SURFACE`           | 100 k | 0.04 / 0.04 | 0.84 / 2.52  | 0.69 / 1.36 | 10.95 / 15.62, 91 fps  |

The draw is the cost, and it is the fill at 2160 × 3840, not the count alone: points and streaks
grow faster than their count once many land on one pixel (8 M points 9 times the draw of 2 M), and
blobs and the surface by their sprites' area, `radius` 24 pixels, their p95 several times their mean
where a strong drop's sprite grows to twice the radius **(deduction)**. The advection is 0.2 ms a
million particles. At its budget below, every look draws in less than the grid's composite, which
marches 128 layers at 4K where the particles' march takes 16 slices.

## The budget

One count holds for every look, since `count` is a `Field.INIT`; what each look fits in 16.7 ms
with the pose, on 256 × 448 × 128:

| `draw`, `overlap`   | Count within 60 fps | Measured at it                    |
|---------------------|---------------------|-----------------------------------|
| `POINTS`, occluded  | 2 M                 | 11.20 / 17.65                     |
| `POINTS`, additive  | 8 M **(deduction)** | 16 M at 15.59 / 18.34             |
| `STREAKS`, occluded | 1 M                 | 10.04 / 12.00                     |
| `BLOBS`, occluded   | 100 k               | 10.95 / 20.24, the p95 its spikes |
| `SURFACE`           | 100 k               | 10.95 / 15.62                     |

## The baseline

The defaults (`modules/flow/fluid_3d/fluid_settings.py`): the grid `width` 256, `height` 448,
`depth` 128, 0.5 L deep; `input.z_blur` 0.075 L, a body's
thickness; the particles' `count` 2 M, the points' budget, and their ranges to what fits:
`count` 10 k to 8 M, `rate` 0.01 to 50, `radius` 1 to 48 pixels, `spread` 0 to 10. The settings file
takes the grid, the spread and, for its streaks, 1 M.

Each recommendation timed as set, the other particle settings at their defaults:

| Run                           | advect velocity | density     | pressure    | composite   | the step      | `Render update` | the frame             |
|-------------------------------|-----------------|-------------|-------------|-------------|---------------|-----------------|-----------------------|
| grid, `SEMI_LAGRANGIAN`       | 0.40 / 0.77     | 0.43 / 0.85 | 5.24 / 6.83 | 2.44 / 3.94 | 10.97 / 13.37 | 6.53 / 9.96     | 13.98 / 17.94, 72 fps |
| grid, `MACCORMACK`            | 1.11 / 1.72     | 1.28 / 2.18 | 4.81 / 6.67 | 2.43 / 3.61 | 12.17 / 15.11 | 6.24 / 9.43     | 15.28 / 19.29, 65 fps |
| grid, MacCormack, bandpass on | 1.10 / 1.68     | 1.14 / 1.92 | 4.59 / 6.46 | 2.40 / 3.70 | 11.58 / 14.87 | 8.98 / 23.95    | 16.02 / 26.47, 62 fps |
| 2 M `POINTS`, occluded        | 1.12 / 1.65     | 0.34 / 0.68 | 4.59 / 6.33 | 3.05 / 5.16 | 11.24 / 14.35 | 10.95 / 28.72   | 16.11 / 31.35, 62 fps |
| 8 M `POINTS`, additive        | 1.10 / 1.63     | 1.29 / 2.11 | 4.66 / 6.36 | 1.64 / 2.79 | 10.80 / 13.51 | 10.30 / 27.80   | 15.34 / 30.50, 65 fps |
| 1 M `STREAKS`, occluded       | 1.12 / 1.66     | 0.18 / 0.21 | 4.61 / 6.42 | 1.87 / 3.44 | 10.02 / 12.74 | 10.01 / 25.37   | 14.36 / 28.40, 70 fps |
| 100 k `BLOBS`, occluded       | 1.17 / 1.71     | 0.05 / 0.05 | 4.53 / 6.30 | 2.29 / 4.49 | 10.37 / 13.57 | 8.02 / 20.32    | 14.13 / 24.12, 71 fps |
| 100 k `SURFACE`               | 1.16 / 1.76     | 0.05 / 0.05 | 4.89 / 6.86 | 1.70 / 3.78 | 10.18 / 13.32 | 10.06 / 25.06   | 14.55 / 27.85, 69 fps |

Every baseline holds 60 fps in the mean, 62 to 72 fps; none holds it at the p95. Two things set the
p95, not the fluid. `Render update`, the CPU side of the render, spikes to a p95 of 20 to 29 ms
in the particle runs against 9 to 10 in the grid's. And the pose ran harder in these runs than in the
sweep above: the person detection 2800 to 2970 times a minute against 2040 to 2230, and with it the
GPU passes 1 to 1.5 ms longer (vorticity 1.67 against 1.28 at the same grid, the step 12.2 against
10.7). So two runs of one configuration differ by that much; the tables above compare runs made
back to back.

## Faster

The technical changes that would make the fluid and the particles faster, ordered by the time each is
expected to give back at the baseline: 256 × 448 × 128 with MacCormack, the step 12.2 ms, the output
at 2160 × 3840 and every stage as it is. Nothing here turns a feature off or lowers a resolution. An
estimate is **(deduction)** unless its source measured it; a source's numbers are on its own scene.

### The fluid

| #   | Change                                                                                                                                                                                                                                                                                                                                                                                                             | Its share now                                                                      | Expected back                                                                                                                                                                                         | Source                                                                                                                                                                                                                           |
|-----|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1   | The pressure by multigrid: a V-cycle, restriction to 128 × 224 × 64 and down, smoothed by red-black Gauss–Seidel, warm-started from the last step's pressure as now; or that cycle as the preconditioner of a conjugate gradient (MGPCG)                                                                                                                                                                           | 4.8 ms, 40 Jacobi iterations                                                       | 2.5 to 3.5 ms                                                                                                                                                                                         | one V-cycle converges like about a thousand Jacobi iterations at the cost of about ten (gist); 3 × the accuracy of Jacobi in the same time on the GPU (Glimberg 2009); convergence independent of the grid's size (McAdams 2010) |
| 2   | The pressure by red-black Gauss–Seidel with over-relaxation (SOR) in place of Jacobi: the cheap form of 1, one solve, two colors a sweep, each color from the other's fresh values                                                                                                                                                                                                                                 | the same 4.8 ms                                                                    | 1.5 to 2.5 ms, the same residual in about half the sweeps                                                                                                                                             | red-black ordering keeps most of Gauss–Seidel's lead on Jacobi in parallel (Pyroclast; Astaroth); Jacobi converges slowly (FLIP on GPU)                                                                                          |
| 3   | The composite's early exit, which never fires: it stops only at `glow` 0, and the settings file's 0.1 keeps every ray marching all 128 layers for the additive sum; instead the additive sum stopped with the transmittance where it is under the output's precision, and empty space skipped by a coarse occupancy volume (the density's max over 8 × 8 × 8 cells), the ray stepping a block at a time where it is empty | 2.4 ms, 128 steps over 8.3 M pixels                                                | 0.5 to 1.5 ms, by how much of the box is empty or already opaque                                                                                                                                      | min-max octrees and occupancy grids in volume renderers                                                                                                                                                                          |
| 4   | Passes fused, each field read once: the dampen into the velocity's advection; the curl and the confinement force in one pass with the curl in shared memory; the divergence into the first Jacobi dispatch; the body force's and the boundary's injections in one pass                                                                                                                                             | dampen 0.4, vorticity 1.7, inject 0.8, the divergence in the pressure              | 1 to 1.5 ms                                                                                                                                                                                           | the stencils are bandwidth-bound; kernel fusion and blocking (Intel 3.5D blocking, Aalto)                                                                                                                                        |
| 5   | The temperature cleared once when `buoyancy` goes to 0, not both buffers every step, and its injection skipped while it is 0; nothing reads it then                                                                                                                                                                                                                                                                | 0.4 ms                                                                             | 0.4 to 0.5 ms                                                                                                                                                                                         | the code: `Fluid3D._advect_temperature`                                                                                                                                                                                          |
| 6   | The 3D stencil passes on 3D workgroups: the advections, the curl, the divergence and the gradient run 16 × 16 × 1, one layer a group, so a group's z neighbors come from another group's reads; 8 × 8 × 4 groups keep the three neighbors in the cache                                                                                                                                                             | the advections 1.5, vorticity 1.7, the gradient and the divergence in the pressure | 0.3 to 0.6 ms                                                                                                                                                                                         | 3D blocking of stencils (Intel 3.5D blocking)                                                                                                                                                                                    |
| 7   | MacCormack in one dispatch: the forward trace, the error and the clamp in the predictor's pass, the predictor kept in registers, so each field is written once and read once instead of twice                                                                                                                                                                                                                      | +0.7 ms on the velocity, +0.85 on the density                                      | 0.4 to 0.6 ms                                                                                                                                                                                         | the step's three passes read each field three times                                                                                                                                                                              |
| 8   | A sparse grid: bricks of 8³ or 16³ cells, only those with velocity or density stepped (GVDB, EmberGen 2)                                                                                                                                                                                                                                                                                                           | every pass                                                                         | with the body alone in the box, up to half the step; the velocity fades over 60 s and the walls are closed, so the water fills the box over time and the gain goes to 0; the density's passes keep it | Wu et al. 2018; JangaFX                                                                                                                                                                                                          |

### The particles

| #   | Change                                                                                                                                                                                                                              | Its share now                                                       | Expected back                                            | Source                                                                                                      |
|-----|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|----------------------------------------------------------|-------------------------------------------------------------------------------------------------------------|
| 1   | Points and streaks rasterized in compute, not through the vertex and blend units: each particle adds its value by fixed-point `atomicAdd` into its slice of a storage buffer; a streak as a Bresenham line of the same adds         | the points' draw, 2.7 ms at 2 M, 10 at 8 M; the streaks' 1.5 at 1 M | 2 to 5 × on the draw                                     | Schütz 2019: 5 to 10 × faster than `GL_POINTS` at 1-pixel points, less above 2 pixels; `compute_rasterizer` |
| 2   | Weighted blended order-independent transparency in place of the 16 depth slices: two targets at the output, no layered draw, no 1 GB of slices cleared and marched a frame, near density over far by a depth weight                 | the slices' clear and march, 0.4 ms, and the layered draw           | the march, the clear and a third to half of the draw     | McGuire and Bavoil 2013                                                                                     |
| 3   | The blobs' and the spheres' sprites cut at 2 sigma instead of their full quad: a gaussian beyond 2 sigma holds 5% of its mass; and the growth capped under twice `radius`, since a sprite twice as wide fills four times the pixels | the blobs' p95, 9 ms of draw at 100 k, 30 at 500 k                  | half the fill; most of the p95                           | measured above: the mean 1.3 against the p95 9                                                              |
| 4   | The surface's filter as a narrow-range filter, which keeps the edges with fewer passes, and the narrow band: only the particles at the liquid's surface drawn into the depth and thickness                                          | the surface's march, 0.8 ms, and its draw                           | 0.3 to 1 ms; 2.4 × on the surface pass                   | Truong and Yuksel 2018; Oliveira and Paiva 2022                                                             |
| 5   | The draw by the alive count: `glDrawArraysIndirect` with the count the emission's head gives, so the vertex shader runs for the particles there are, not for every slot of the ring                                                 | the vertex shader over `count` slots a frame                        | up to the ring's empty share; 0 once it wraps            | the code: the draw over `count`                                                                             |
| 6   | The ring sorted by the Morton order of the particles' cells now and then (a bitonic sort in compute), so a group's particles read the same velocity texels                                                                          | the advection, 0.2 ms a million                                     | under 0.5 ms at the baseline; 1.5 to 2 × at 8 M and more | a 3.2 × gain from sorting in a molecular-dynamics benchmark (NVIDIA forum); Morton-sorted SPH               |

### How each is judged

The changes above, one at a time, numbered here as [Measured](#measured) lists them. Each is built behind its own
switch, measured against the baseline, and then kept one of two ways or dropped:

| Outcome                                           | Kept as                                                                                                 |
|---------------------------------------------------|---------------------------------------------------------------------------------------------------------|
| faster, and the same result                       | a replacement: the old path removed, no setting                                                         |
| faster, and a different result (a solver, a look) | an option on the panel, as a field's `advection` is, the current way staying the default until the operator picks |
| not faster                                        | dropped, its row kept under Measured                                                                    |

The test, the same for every item: three timing runs back to back, baseline, change, baseline
(`-timing 60 -warmup 10`, the pose on, standmoves (gone)), the pass's own GPU timer the measure: the two
baselines' difference is the noise, and the change counts as faster when it beats the pass it
replaces by at least 2.5 times that; then
`scripts/fluid_compare.py` on stillslowfast (gone), A the baseline, B the change, its numbers and the
composited output side by side (a `--save` to add). The same numbers and the same picture: a
replacement. Different: an option, judged on the look in the app.

| #   | Change                                                   | Expected                                  | Kept as, if faster                                                                      |
|-----|----------------------------------------------------------|-------------------------------------------|-----------------------------------------------------------------------------------------|
| 1   | the temperature cleared once, its injection skipped at 0 | 0.4 to 0.5 ms                             | replacement                                                                             |
| 2   | the composite's early exit and the occupancy volume      | 0.5 to 1.5 ms                             | replacement                                                                             |
| 3   | 3D workgroups for the stencil passes                     | 0.3 to 0.6 ms                             | replacement                                                                             |
| 4   | MacCormack in one dispatch                               | 0.4 to 0.6 ms                             | replacement                                                                             |
| 5   | fused passes                                             | 1 to 1.5 ms                               | replacement                                                                             |
| 6   | red-black SOR                                            | 1.5 to 2.5 ms                             | option, decided: `pressure.solver`, `JACOBI` (the default), `SOR`, whatever it measures |
| 7   | multigrid, or MGPCG                                      | 2.5 to 3.5 ms                             | option, decided: the same option gains `MULTIGRID`                                      |
| 8   | the sparse grid                                          | 0 to half the step                        | its plan written, not built: it touches every pass                                      |
| 9   | the sprites cut at 2 sigma                               | half the blobs' fill                      | replacement; the growth cap stays as it is, a look                                      |
| 10  | the draw by the alive count                              | the ring's empty share                    | replacement                                                                             |
| 11  | weighted blended OIT                                     | the march, the clear, a third of the draw | option: `overlap` gains `WEIGHTED`                                                      |
| 12  | points and streaks rasterized in compute                 | 2 to 5 × on the draw                      | replacement for points; streaks if the lines match                                      |
| 13  | the narrow-range filter and the narrow band              | 0.3 to 1 ms                               | the band a replacement; the filter an option if the surface differs                     |
| 14  | the Morton sort                                          | under 0.5 ms at 2 M                       | replacement; the ring's fade must then go by the particle's age, not its slot           |

Beside 5 and 6, the memory a step: the bytes read and written per cell by every pass, counted from
the shaders before and after, since the passes are bandwidth-bound and the three force and curl
volumes (24 bytes a cell) exist only between passes. A winning solver becomes the settings file's
`pressure.solver` too.

What each came to is under [Measured](#measured): kept as replacements 1, 3, 5,
9 and 10; options 6 (`SOR`), 7 (`MULTIGRID`, the settings file's) and 11 (`WEIGHTED`); dropped 2, 12 and 13,
slower; not built 4 and 14, for the reasons there; 8 parked ([FLOW_PLAN.md](FLOW_PLAN.md#parked)).

The panel gains at most three options from it: `pressure.solver`, `overlap`'s `WEIGHTED`, and the
surface's filter if it comes. Everything else is the same picture faster, and leaves no trace but
its row under Measured.

### Measured

Each change, by its number in [How each is judged](#how-each-is-judged), against the code before it, three runs back to back (`trial_runs.py`, the settings file with the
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

### What sets the p95

Not the fluid: `Render update`, the CPU side of the render, spikes to a p95 of 20 to 29 ms in the
particle runs against 9 to 10 in the grid's, with a mean of 8 to 11. A py-spy profile of a particle
run finds the call; the p95 then falls to the mean, about 15 ms.

Sources: [McAdams, Sifakis, Teran 2010](https://pages.cs.wisc.edu/~sifakis/project_pages/mgpcg.html);
[Glimberg et al. 2009](https://diglib.eg.org/items/22d6a58b-5efa-4cc9-b204-24bbbe2b4108/full);
[a multigrid against Jacobi write-up](https://gist.github.com/61315/55f11aba9ba77c76aeb8f004e58f650f);
[Pyroclast, red-black Gauss–Seidel](https://arxiv.org/pdf/2603.14040);
[Astaroth, Poisson solvers](https://arxiv.org/pdf/2605.03563);
[FLIP on CPU and GPU](https://arxiv.org/pdf/2404.01931);
[3.5D blocking, Intel 2010](https://ieeexplore.ieee.org/document/5645463/keywords);
[compressible flow on GPUs, Aalto](https://ar5iv.arxiv.org/html/1707.08900);
[Wu et al. 2018, sparse volumes](https://people.csail.mit.edu/kuiwu/gvdb_sim.html);
[EmberGen 2's sparse solver](https://www.cgchannel.com/2025/01/check-out-the-new-features-due-in-embergen-2-0);
[min-max octree volume rendering](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7242401);
[Schütz 2019, point clouds in compute](https://arxiv.org/pdf/1908.02681), [its code](https://github.com/m-schuetz/compute_rasterizer);
[McGuire and Bavoil 2013](https://www.jcgt.org/published/0002/02/09/paper.pdf);
[Truong and Yuksel 2018](https://www.cemyuksel.com/research/papers/narrowrangefilter.pdf);
[Oliveira and Paiva 2022](https://diglib.eg.org/handle/10.1111/cgf14510);
[sorting particles by a space-filling curve](https://forums.developer.nvidia.com/t/fast-texture-fetching-an-algorithm-for-fast-texture-fetching/5489);
[StarsX/Smoke3D, a compute-shader 3D smoke](https://github.com/StarsX/Smoke3D).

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

## The 2D flow

low_flow's chain, a time, 19 November, commit c796999b, `launcher.py -app superficial_flow -sim -ni -timing 60
-warmup 10`, the measure recording (`20261112-125832_measure_v2`), the settings file `studio.json` as saved: the view
448 × 800, the fluid's grid 1080 × 1920 with its density at 2160 × 3840; the segmentation and the pose on, on the
same GPU; one run, mean / p95 ms:

| Stage                     | Timer                       | 19 Nov                |
|---------------------------|-----------------------------|-----------------------|
| image upload              | `GPU Image Upload`          | 0.73 / 1.70           |
| segmentation              | `Segmentation`              | 7.67 / 11.86          |
| pose model                | `Pose Detection`           | 5.65 / 9.98           |
| view                      | `GPU view`                  | 2.89 / 6.21           |
| motion                    | `GPU motion`                | 0.21 / 0.14           |
| bridge, lowpass           | `GPU bridge lowpass`        | 0.02 / 0.02           |
| bridge, bandpass          | `GPU bridge bandpass`       | 0.12 / 0.12           |
| bridge, the mixes         | `GPU bridge mix`            | 0.24 / 0.75           |
| bridge                    | `GPU bridge`                | 0.40 / 0.97           |
| fluid, inject             | `GPU fluid inject`          | 0.09 / 0.11           |
| fluid, the step           | `GPU fluid`                 | 1.09 / 2.01           |
| the frame                 | `Render interval`           | 5.14 / 9.09, 195 fps  |

The perception keeps up with the camera: 2995 captures in 60 s, 49.9 a second, the segmentation's p99 15.73 under
the 20 ms a frame; the pose 25 a second, at its interval. The render runs over three times the 60 fps it aims at.
`GPU fluid` holds the whole step, its passes without timers of their own.

`GPU view` brackets `ViewLayer.update`: the crop and `ViewMask.place`, which hands the mask from CUDA to GL
([`gl.Tensor`](../gl/texture/tensor.py)). The table holds the parts of it and of the image before it, a time, 1 December
22:57 to 23:03, commit adf486574 **(deduction, from the start time)**, low_flow `-sim`, the recording
`20261201-210819_LowMeasure`, the settings files `setup/settings.json` and `flow/settings.json` **(deduction)**,
`v_sync` off, 30 s after 10 s of warm-up, median / p99 ms, the runs of a cell in run order. The hand-over is the map,
the copy and the unmap; image + view is one timer over both:

| Part                    | As it is                                       | No mask upload                                 | No segmentation | Made-up mask   |
|-------------------------|------------------------------------------------|------------------------------------------------|-----------------|----------------|
| `GPU view`              | 1.414 / 5.308, 1.465 / 6.109, 1.424 / 7.035    | 0.023 / 0.024, 0.024 / 0.025, 0.023 / 0.025    | 0.015 / 0.029   | 1.453 / 10.205 |
| crop                    | 0.008 / 0.009, 0.008 / 0.008, 0.008 / 0.009    | 0.008 / 0.008, 0.008 / 0.009, 0.008 / 0.009    | 0.008 / 0.019   | 0.008 / 0.018  |
| mask, hand-over         | 1.417 / 6.129, 1.466 / 6.170, 1.430 / 7.081    | none                                           | none            | 1.422 / 10.170 |
| mask, buffer to texture | 0.006 / 0.007, 0.006 / 0.007, 0.006 / 0.007    | none                                           | none            | 0.006 / 0.007  |
| image into GL           | 0.395 / 2.593, 0.444 / 4.230, 0.421 / 4.019    | 1.577 / 6.289, 1.544 / 5.859, 1.609 / 7.057    | 1.529 / 8.237   | 0.409 / 3.261  |
| image + view            | not timed, 1.918 / 7.513, 1.851 / 8.216        | not timed, 1.568 / 5.883, 1.631 / 7.081        | not timed       | not timed      |
| `Segmentation`          | 8.697 / 17.531, 5.286 / 15.718, 5.781 / 17.594 | 6.654 / 16.311, 6.732 / 14.287, 6.677 / 18.443 | off             | off            |

No mask upload leaves the upload out; no segmentation turns the model off; made-up mask, with the model off, uploads a
mask of 1024 × 576 each frame, where the segmentation's is 1024 × 768.

deep_flow's parts, a time, one run, the same method, the commit not noted, the recording
`20261130-170746_DeepMeasurement`, the settings files `setup/settings.json` and `flow/mattijs.json` **(deduction)**,
median / p99 ms. `DeepFlowRender` updates the image, the depth and the view in that order, so one timer over the three
holds the depth's hand-over:

| Part                 | deep_flow     |
|----------------------|---------------|
| image into GL        | 0.227 / 0.365 |
| depth into GL        | 0.286 / 1.893 |
| `GPU view`           | 0.200 / 0.208 |
| image + depth + view | 0.718 / 2.703 |

The hand-over to the next GL draw, a time, an Nsight Systems capture of low_flow, commit adf486574, the same recording,
30 s after 10 s of warm-up, one run, ms. The draws cluster near 1.6 and 3.2 ms after the call:

| From, to                                          | Median | p90  |
|---------------------------------------------------|--------|------|
| the mask's copy called, its end (1281 hand-overs) | 0.22   |      |
| the mask's copy's end, the next GL draw           | 1.66   | 3.12 |
| the image's copy's end, the next GL draw          | 0.33   | 1.50 |

- The view's time is the mask's hand-over; without the upload the view takes 0.023 to 0.024 ms
- It is not the segmentation's work: with the model off and a made-up mask uploaded the median is the same
- Without the mask's upload the image's hand-over takes the time; a frame pays one wait, at the first hand-over GL
  needs **(deduction)**
- The hand-over's time is GL's wait after the copy is done, not the copy **(deduction)**
- deep_flow's wait is mostly hidden in its GPU's other work **(deduction)**
- The wait holds the GL queue, so the motion, the bridge and the fluid queued after it start later **(deduction)**
