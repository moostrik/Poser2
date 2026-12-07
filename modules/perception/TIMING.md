# The perception's timing

What the models cost and how their outputs held through the package's refactor (plans A to I, November 2026). The
design is in [PERCEPTION.md](PERCEPTION.md); this document holds the numbers. **(deduction)** marks what is inferred
from them.

## The configuration

| What      | Here                                                                          |
|-----------|-------------------------------------------------------------------------------|
| GPU       | GeForce RTX 4090, 24 GB, driver 621.24                                        |
| Libraries | torch 2.14.1 (CUDA 13.0), TensorRT 11.4.0.106, ONNX Runtime 1.31.1            |
| Recording | `20261112-125832_measure_v2` (still, then an arm sideways, slow then fast)    |
| App       | deep_flow `-sim`, its settings file: the pose every other frame, the fluid on |

## How the outputs are checked

On the recording in the app, a probe (`inference_probe.py`, not committed) adds the segmentation and its crop
(`reset_interval` 1, so no run's drops carry into its masks), the previous crop and the optical flow, and the pose on
every frame (`pose_crop.interval` 1: at 2, which half of the frames is posed differs per run **(seen)**). It keys every
output by the recording's frame, crops every frame with one baseline run's boxes (the tracker gives each run slightly
other boxes **(seen)**), and compares two runs on the frames whose inputs were byte-equal (each crop's fingerprint as
handed to the model). The same engine on the same input gives the same numbers, so a difference is a fault
**(deduction)**. A frame whose crops differ while its box is the same has two players: the probe keys a frame's crop by
its time **(deduction)**. An old commit runs from a copy outside the repository, the models linked in.

`scripts/model_benchmark.py` times each model alone on the GPU: 300 runs after 50, the crop models on seeded crops (or
`--image`), the detectors on one uploaded photo, its outputs against an earlier run (`--reference`), on TensorRT or
ONNX Runtime.

## The refactor's steps, in the app

Mean / p99 ms of the pose as deep_flow runs (its settings file), and the outputs against the run before **(seen, one run a
step unless said)**:

| Step                     | Model        | Pose mean / p99 (ms) | Frames compared | Frames that differ | Max difference   |
|--------------------------|--------------|----------------------|-----------------|--------------------|------------------|
| A1 e754ddee x2           | pose         | 25.07 / 39.23        | 163             | 0                  | 0                |
| A1 e754ddee x2           | segmentation |                      | 39              | 0                  | 0                |
| A1 e754ddee x2           | optical flow |                      | 45              | 1                  | 2.05 px          |
| A1 refactor              | pose         | 25.17 / 39.73        | 168             | 0                  | 0                |
| A1 refactor              | segmentation |                      | 43              | 2                  | 1.0              |
| A1 refactor              | optical flow |                      | 51              | 5                  | 7.34 px          |
| B1 crops' event          | pose         | 25.17 / 39.27        | 144             | 0                  | 0                |
| B1 crops' event          | segmentation |                      | 44              | 2                  | 1.0              |
| B1 crops' event          | optical flow |                      | 56              | 0                  | 0                |
| C1 no locks              | pose         | 25.00 / 39.34        | 245 (B1's)      | 0                  | 0                |
| C1 no locks              | segmentation |                      | 122 (B1's)      | 0                  | 0                |
| C1 no locks              | optical flow |                      | 142 (B1's)      | 0                  | 0                |
| D1 the color in a kernel | pose         | 25.19 / 38.46        | 472             | 70                 | 0.003, one 0.648 |
| D1 the color in a kernel | segmentation |                      | 445             | (2 masks NaN)      | foreground 0.038 |
| D1 the color in a kernel | optical flow |                      | 414             |                    | 0.028 px         |
| E1 the crop step         | pose         | 20.75 / 34.48        | 521 (B2's)      | 0                  | 0                |
| E1 the crop step         | segmentation |                      | 982 equal crops | 1, B2's run's      | 1.0              |
| E1 the crop step         | optical flow |                      | 952 equal pairs | 0                  | 0                |
| E2 two engines           | pose         | 20.84 / 34.66        | 547 (E1's)      | 0                  | 0                |
| E2 two engines           | segmentation |                      | 1000 equal      | 0                  | 0                |
| E2 two engines           | optical flow |                      | 951 equal pairs | 0                  | 0                |
| E3 the worker base       | pose         | 12.32 / 30.93 (1)    | 512             | 0                  | 0                |
| E3 the worker base       | segmentation |                      | 914             | 0                  | 0                |
| E3 the worker base       | optical flow |                      | 875             | 0                  | 0                |
| G2 the perception frame  | pose         | 12.73 / 27.75 (1)    | 529             | 0                  | 0                |
| G2 the perception frame  | segmentation |                      | 916             | 0                  | 0                |
| G2 the perception frame  | optical flow |                      | 876             | 0                  | 0                |

(1) The probe's run, all four models together, not deep_flow as it is.

- Before B1 the segmentation and the optical flow read their crops without waiting for them; the pose, which waited,
  never differed: the frames that differ in A1 are crops read before they were written **(deduction)**
- D1: the color's conversion in one CUDA kernel differs from torch ops' by at most one float16 step; a pose point that
  differs moves one SimCC bin (0.003), one point moved 0.648, a keypoint whose two peaks were nearly equal
  **(deduction)**. Its two NaN masks were the segmentation handing on its foreground while its stream still wrote it,
  the reason for `segmentation.Image.ready` (B2) **(seen)**
- C1, the TensorRT models without a lock between them, all four models in the probe: in 30 s the pose ran 1441
  batches against 675, the drops fell from 1604 to 472 (pose), 1604 to 106 (segmentation), 1612 to 584 (flow), the
  pose's mean / p99 from 20.9 / 51.2 to 15.7 / 38.4 ms, the segmentation's from 16.4 / 35.2 to 9.8 / 19.7 **(seen)**
- E1's faster pose in deep_flow as it is (20.75 against D1's 25.19) has no cause in E1, so it is not claimed
  **(deduction)**
- G2: the view ran 2973 frames in 60 s **(seen)**

The upload, `scripts/gpu_input_timing.py` on a 992x800 recording against torch ops: NV12 from 23 GPU ops to 2, 0.922
to 0.571 ms; BGR from 8 to 2, 0.353 to 0.240 ms; the image's largest difference 0.000488, an eighth of 1/255. In
deep_flow as it is the upload (`GPU Image Upload`) went from 5.00 / 23.71 to 2.95 / 17.84 ms **(seen)**.

## Each model alone, ONNX Runtime and TensorRT

`scripts/model_benchmark.py`, 2026-11-18, E1 (916ff89a) against G4 (5650faf1), mean / p99 ms **(seen)**:

| Model                          | TensorRT E1 | TensorRT G4 | ONNX E1       | ONNX G4       | Outputs G4 against E1 |
|--------------------------------|-------------|-------------|---------------|---------------|-----------------------|
| pose (hd_trio, batch 3)        | 3.23 / 4.31 | 3.34 / 4.69 | 3.55 / 5.27   | 3.69 / 5.11   | exact                 |
| segmentation (EXTREME, b. 3)   | 5.60 / 6.75 | 5.61 / 6.88 | 22.56 / 24.33 | 22.69 / 24.28 | exact (1)             |
| optical flow (deep_flow, b. 1) | 5.39 / 6.25 | 5.61 / 6.70 | (2)           | 13.30 / 14.79 | exact                 |
| person (deep_flow, 640x512)    | 1.34 / 2.57 | 1.42 / 2.97 | (2)           | 2.89 / 4.15   | exact                 |
| face (smile, SCRFD + 106)      | 4.16 / 6.22 | 4.77 / 6.18 | 5.08 / 6.49   | 5.24 / 6.67   | exact                 |

(1) ONNX's foreground is the crops times the mask, as TensorRT's; the mask is exact. (2) At E1 the person detector's
ONNX runner refused the model's symbolic output size and loaded nothing, so that run stopped there.

- A run's spread is about a millisecond: a second face run gave 3.66 / 5.17 against 3.68 / 5.07 **(seen)**
- The pose on ONNX ran 3.3 or 5.1 ms from one run to the next on the same code **(seen)**; cuDNN's exhaustive search
  choosing another algorithm at each load is the likely cause **(deduction)**
- ONNX Runtime against TensorRT: the pose is as fast; the segmentation and the flow take two to four times as long
  **(seen)**, as TensorRT fuses their many small steps **(deduction)**

### The PC person detector at P1080

`PersonDetector` alone, as low_flow runs it on `device` `PC` ([PERCEPTION.md](PERCEPTION.md#the-perception-stage)). Time per frame on an empty `P1080` frame, 500 runs each, batch 1, FP32, GPU otherwise idle, with the frame resized and converted on the CPU:

| Resolution   | ONNX, back to back | TensorRT, back to back | ONNX, at 60 Hz | TensorRT, at 60 Hz |
|--------------|--------------------|------------------------|----------------|--------------------|
| `R640X512`   | 5.6 ms             | 4.6 ms                 | 10.1 ms        | 9.0 ms             |
| `R512X416`   | 4.6 ms             | 4.0 ms                 | 8.4 ms         | 8.1 ms             |
| `R480X384`   | 4.3 ms             | 3.6 ms                 | 8.2 ms         | 7.4 ms             |

The times cover the preprocessing, inference and decoding; with the preprocessing on the GPU they are not measured. At 60 Hz the GPU drops to idle clocks between runs, which nearly doubles them, and the slowest frame at `R640X512` was 20.1 ms on both runtimes. Back to back, the slowest frame at any size was about 8 ms. Both runtimes find the same players on a photo of people, with scores within 0.001 and boxes within 0.03 px. ONNX Runtime stays the default, as TensorRT saves about 1 ms and shares the GPU with the other TensorRT models.

## The segmentation every frame

RVM on one player, TensorRT FP16, at each size, mean / p50 / p99 ms, 2026-11-19, af0063c2 **(seen)**. Alone:
`scripts/model_benchmark.py --app superficial_flow --models segmentation`, 1000 runs after 100, the crop at the
model's size. In the app: low_flow `-sim` on `20261112-125832_measure_v2`, 20 s, the segmentation on every frame
(1000 of 1000), the pose (256x192) on every other, the view and the color on, its `Segmentation` timer.

| Size      | Alone              | In the app          |
|-----------|--------------------|---------------------|
| 256x192   | 1.55 / 1.40 / 2.97 |                     |
| 384x288   | 1.62 / 1.43 / 2.87 |                     |
| 512x384   | 1.64 / 1.50 / 2.79 |                     |
| 1024x768  | 2.75 / 2.37 / 4.38 | 7.96 / 7.83 / 12.73 |

In the app the timer holds the wait for its crops and for the GPU the pose and the render share **(deduction)**.

## The mask at the crop's size

RVM exported with its refiner (`tools/models/export_rvm_to_onnx.py`): the crop in at its size, the network at 480x640,
the matte out at the crop's size. Against RVM's own PyTorch forward in FP32 at `downsample_ratio` 0.8, on 200
consecutive crops of `20261201-210819_LowMeasure` at 600x800 (one player), the recurrent states carried, the matte's
difference in [0, 1], 2026-12-02 (`check.py`, not committed) **(seen)**:

| What                              | Max    | p99.9  | Mean     | Pixels off > 1/255 |
|-----------------------------------|--------|--------|----------|--------------------|
| The export's graph, PyTorch FP32  | 0      | 0      | 0        | 0                  |
| RVM PyTorch FP16                  | 0.1162 | 0.0313 | 0.000245 | 1.51%              |
| Engine, 180 layers (dynamic)      | 0.0834 | 0.0262 | 0.000237 | 1.68%              |
| Engine, 180 layers (fixed)        | 0.0890 | 0.0264 | 0.000238 | 1.67%              |
| Engine, 256 to 271 layers         | 0.1719 | 0.0657 | 0.000415 | 2.06%              |
| The refiner alone, FP16 vs FP32   | 0.0061 | 0.0009 | 0.000010 | 0                  |

The old engines the same way, against RVM PyTorch FP32 at ratio 1 at their size: `ULTRA` 0.000190 mean (PyTorch FP16
0.000136), `EXTREME` 0.000386 (0.000322) **(seen)**.

- The refiner in FP16 adds nothing that shows: it stays FP16 **(seen)**
- A build at optimization level 5 comes out with about 180 layers or about 260, from the same graph and settings: of
  two builds each, the 384x512 to 1080x1440 profile gave 181 and 180, the fixed 600x800 256 and 180, a 480x640 to
  864x1152 profile 266 and 271, level 3 259 **(seen)**. The 180-layer builds are the faster (below) and the closer to
  PyTorch (above) **(seen)**; which one a build lands on is TensorRT's timing of its tactics **(deduction)**, so a new
  engine is checked by its layer count

The engines alone, interleaved in rounds of 200 runs on the same crops, the states carried, 2000 runs each, GPU time
(CUDA events) mean / p50 / p99 ms, idle GPU, batch 1 (`engine_bench.py`, not committed) **(seen)**:

| Engine                                   | Layers | Run 1               | Run 2               |
|------------------------------------------|--------|---------------------|---------------------|
| Dynamic 384x512 to 1080x1440, level 5    | 181    | 2.16 / 2.09 / 3.56  | 2.15 / 2.09 / 3.32  |
| Dynamic, again                           | 180    | 2.17 / 2.10 / 3.41  |                     |
| Fixed 600x800, level 5                   | 256    | 2.69 / 2.62 / 4.16  | 2.73 / 2.62 / 4.26  |
| Fixed 600x800, again                     | 180    | 2.24 / 2.11 / 4.70  |                     |
| Dynamic 480x640 to 864x1152, level 5     | 266    | 2.68 / 2.61 / 4.10  | 2.73 / 2.62 / 4.50  |
| Dynamic 384x512 to 1080x1440, level 3    | 259    | 2.83 / 2.72 / 5.19  | 2.81 / 2.71 / 4.44  |
| `ULTRA` 384x512, no refiner              | 227    | 2.30 / 2.23 / 3.54  | 2.30 / 2.22 / 3.69  |
| `EXTREME` 768x1024, no refiner           | 218    | 2.78 / 2.71 / 4.05  | 2.79 / 2.72 / 4.12  |

One crop does not fill the GPU: the time follows the layers launched more than the pixels **(deduction)**.

In low_flow, `-sim` on `20261201-210819_LowMeasure`, its settings file, 40 s from 10 s after the first perception
frame, its `Segmentation` timer, mean / p99 ms; alone, `scripts/model_benchmark.py --app low_flow --models
segmentation`, 1000 runs after 100 on seeded crops, the same timer; 2026-12-02 **(seen)**:

| Engine                                 | Crop     | In the app, run 1 | In the app, run 2 | Alone, run 1 | Alone, run 2 |
|----------------------------------------|----------|-------------------|-------------------|--------------|--------------|
| Dynamic (180 layers), refiner          | 600x800  | 5.40 / 17.81      | 5.32 / 15.66      | 2.35 / 4.57  | 2.30 / 3.99  |
| Fixed 600x800 (180 layers), refiner    | 600x800  | 5.56 / 17.94      | 5.34 / 17.58      | 2.35 / 4.61  | 2.31 / 4.14  |
| `ULTRA`, no refiner                    | 384x512  | 4.87 / 14.37      | 5.05 / 15.86      | 2.44 / 5.36  |              |
| `EXTREME`, no refiner                  | 768x1024 | 6.28 / 17.68      |                   |              |              |

- Each run had a mask on 1770 to 1779 of its about 2000 frames, the rest without a player, and dropped 3 to 9 batches
  in the segmenter (`ULTRA` 4 and 3, the dynamic engine 6 and 7, the fixed 8 and 9) **(seen)**
- The dynamic engine is as fast as the fixed one, alone and in the app: a run's spread is larger than their difference
  **(seen)**. Against `ULTRA` the mask at 600x800 costs about 0.4 ms in the app **(seen)**

With each player's memory kept (`reset_enabled` off, the memory following the player's birth), the same low_flow runs
with the dynamic engine at 600x800, 2026-12-02 **(seen)**:

| Run | Frames with a player | With its mask | Segmenter drops | Starts from zero | `Segmentation` mean / p99 ms |
|-----|----------------------|---------------|-----------------|------------------|------------------------------|
| 1   | 1775                 | 1763          | 13              | 2                | 6.04 / 24.93                 |
| 2   | 1779                 | 1772          | 8               | 2                | 5.25 / 13.72                 |

- A frame with a player lacks its mask only where the segmenter dropped its batch **(seen)**
- Both runs start the player from zero at the same two moments (17.6 and 27.2 s in), where the recording gives the
  slot a new player or none **(deduction)**; the reset at 60 batches cleared it about 30 times in 40 s
- The means are within the spread of the runs above; run 1's p99 and drops are above it, run 2's within **(seen)**

hd_trio `-sim` on `intro_1` (its settings file, `studio`: three OAK-Ds at P720 square, crops 540x720), the PC person
detector on as the recording holds no tracklets, its own engine (batch 3, 207 layers, within PyTorch FP16 as above),
two runs of 40 s from 10 s after the first perception frame, 2026-12-02 **(seen)**: of the frames with a player, 1838
of 1839 and 1836 of 1837 had their mask, a player a camera; the segmenter dropped 2 and 1 batches; `Segmentation`
12.60 / 34.81 and 13.24 / 33.89 ms over 923 batches, the pose 12.66 / 29.67 and the detector 14.98 / 39.70 in the
second.

## The pose models

Idle GPU, TensorRT, 300 crops of three photos, each model at its input size (`h2_fp16.py`, `h3_models.py`, not
committed), 2026-11-18 **(seen)**. A bin is half a pixel of the model's input.

| Engine                     | Mean / p99 ms | Visible points within one bin of its FP32 | Points against l 384x288 FP32 (median / 95%, crop width) |
|----------------------------|---------------|-------------------------------------------|----------------------------------------------------------|
| l 256x192 FP32, batch 1    | 2.89 / 3.96   | the reference                             | 0.0061 / 0.27                                            |
| l 256x192 FP16, batch 1    | 1.34 / 2.43   | 97.0% (99% within 3, max 160)             | 0.0061 / 0.27                                            |
| l 256x192 FP16, every node | 1.43 / 2.67   | 98.4%                                     |                                                          |
| l 256x192 FP32, batch 3    | 3.90 / 7.07   | the reference                             |                                                          |
| l 256x192 FP16, batch 3    | 1.79 / 5.16   | 97.4%                                     |                                                          |
| l 384x288 FP32, batch 1    | 3.03 / 4.08   | the reference                             | the reference                                            |
| l 384x288 FP16, batch 1    | 1.45 / 2.57   | 88% (of its finer bins)                   | 0 / 0.0026                                               |
| x 384x288 FP32, batch 1    | 4.31 / 5.55   | the reference                             |                                                          |
| x 384x288 FP16, batch 1    | 1.68 / 2.77   | 95%                                       |                                                          |

- FP16 takes half the time; the points that move more than a bin are mostly one jumping to another peak of its
  distribution **(seen)**. The engine with its norms in FP16 too does not collapse in TensorRT **(seen)**, as its
  reductions accumulate in FP32 **(deduction)**
- At one player the larger input costs 5% more: one crop does not fill the GPU **(deduction)**
- FP16 on ONNX Runtime, hd_trio's batch 3: 4.04 / 7.06 ms **(seen)**

In deep_flow as it is, the fluid on the GPU, 60 s a model, one run each, 2026-11-18 (the probe's `--as-is` run at
61d1ab9c) **(seen)**:

| Pose model     | COCO AP | Pose mean / p99 ms | Posed / dropped | Render interval mean / p99 ms |
|----------------|---------|--------------------|-----------------|-------------------------------|
| l 256x192 FP32 | 76.7    | 21.85 / 39.00      | 1497 / 0        | 12.93 / 39.73                 |
| l 256x192 FP16 | 76.7    | 20.56 / 36.15      | 1496 / 0        | 12.39 / 38.85                 |
| l 384x288 FP32 | 78.3    | 21.57 / 38.13      | 1496 / 0        | 13.14 / 40.12                 |
| l 384x288 FP16 | 78.3    | 20.14 / 35.95      | 1497 / 0        | 12.39 / 39.57                 |
| x 384x288 FP32 | 78.8    | 23.26 / 40.44      | 1498 / 0        | 13.58 / 40.27                 |
| x 384x288 FP16 | 78.8    | 20.76 / 38.08      | 1497 / 0        | 12.45 / 39.44                 |

Under the fluid the pose takes 20 to 23 ms whichever model: most of it is its wait for the GPU, not the model's own
1.3 to 4.3 ms **(deduction)**. At 59003bd2, HIGH in FP16: 21.0 / 43.5 ms, 1498 posed, none dropped **(seen)**.

## The pose's resolution for several players

hd_trio's and white_space's pose at `STANDARD` (192x256) and `HIGH` (288x384), TensorRT FP16, 2026-11-20, 20dd751c
**(seen)**. Alone: each app's own engine (hd_trio built for batch 3, white_space for 8), 300 batches after 50, seeded
crops at the model's size, idle GPU (`c2_pose_batches.py`, not committed, on `scripts/model_benchmark.py`), its
`Pose Detection` timer, mean / p99 ms:

| Batch | hd_trio STANDARD | hd_trio HIGH | white_space STANDARD | white_space HIGH |
|-------|------------------|--------------|----------------------|------------------|
| 1     | 1.58 / 2.57      | 1.86 / 2.96  | 1.74 / 2.89          | 1.78 / 2.89      |
| 2     | 1.62 / 2.62      | 1.96 / 3.11  | 1.72 / 2.91          | 1.83 / 2.89      |
| 3     | 1.70 / 2.75      | 2.00 / 2.94  | 1.77 / 2.78          | 1.96 / 2.90      |
| 4     |                  |              | 1.81 / 2.87          | 2.06 / 2.96      |
| 5     |                  |              | 1.90 / 3.11          | 2.15 / 3.04      |
| 6     |                  |              | 1.91 / 2.82          | 2.20 / 3.15      |
| 7     |                  |              | 1.94 / 2.71          | 2.29 / 3.15      |
| 8     |                  |              | 2.02 / 2.84          | 2.39 / 3.17      |

In the app: each app `-sim`, its settings file with the resolution set, 60 s after the first pose and 3 s more
(`c2_app_probe.py`, not committed); hd_trio on `intro_1` (two players a set), white_space on
`20260924-161443_3_person_long` (two or three); no recording holds more than three. Mean / p95 / p99 ms:

| What                   | hd_trio STANDARD     | hd_trio HIGH         | white_space STANDARD | white_space HIGH     |
|------------------------|----------------------|----------------------|----------------------|----------------------|
| Pose                   | 9.41 / 13.42 / 16.00 | 9.57 / 14.51 / 16.23 | 9.22 / 16.92 / 29.51 | 9.70 / 18.71 / 27.44 |
| Batches by size        | 2: 1373, 1: 12       | 2: 1372, 1: 14       | 3: 605, 2: 757       | 3: 606, 2: 757       |
| Dropped                | 2                    | 0                    | 0                    | 0                    |
| Render interval (mean) | 21.5                 | 21.3                 | 12.5                 | 13.3                 |

With every pose batch filled to the engine's maximum by repeating the real crops, the extra results dropped
(`c2_app_probe.py --fill`), the same recordings, 60 s each, mean / p95 / p99 ms:

| What                   | hd_trio STANDARD, 3  | hd_trio HIGH, 3      | white_space STANDARD, 8 | white_space HIGH, 8  |
|------------------------|----------------------|----------------------|-------------------------|----------------------|
| Pose                   | 8.29 / 12.05 / 13.87 | 10.91 / 15.15 / 17.33 | 10.41 / 15.89 / 23.43  | 12.04 / 16.50 / 19.47 |
| Dropped                | 3                    | 1                    | 0                       | 0                    |
| Render interval (mean) | 20.7                 | 21.5                 | 12.8                    | 13.3                 |

- Alone the model barely grows with the batch: most of its time is fixed cost; `HIGH` adds 0.04 to 0.37 ms
  (white_space, one to eight players) **(deduction from the table)**
- In the app `HIGH` adds 0.15 ms to hd_trio's pose and 0.5 ms (1.8 at p95) to white_space's, at two or three
  players; the pose's in-app time is mostly its wait for the GPU it shares with the render **(deduction)**
- At full batches `HIGH` adds 2.6 ms to hd_trio's pose (3 players) and 1.6 ms to white_space's (8), no drops either
  way **(seen)**
- One run each: hd_trio's filled `STANDARD` run came out faster than its unfilled one, so a run's spread is about
  1 ms; white_space's render interval, up to 0.8 ms longer at `HIGH`, may be that spread **(deduction)**

## The pose's decode

The SimCC decode on the GPU (two max with their indices, a minimum, 17 points and scores a player back) against the
numpy decode on the CPU, the real model's outputs, 330 batches a size: the same points and scores in every batch
**(seen)**. From the model's end to the poses on the CPU, mean / p99 ms, idle GPU, 2026-11-18 **(seen)**:

| Players | numpy, TensorRT | GPU, TensorRT | numpy, ONNX   | GPU, ONNX     |
|---------|-----------------|---------------|---------------|---------------|
| 1       | 0.124 / 0.190   | 0.226 / 0.393 | 0.136 / 0.226 | 0.240 / 0.503 |
| 2       | 0.146 / 0.217   | 0.232 / 0.411 | 0.152 / 0.233 | 0.241 / 0.458 |
| 3       | 0.164 / 0.211   | 0.242 / 0.456 | 0.168 / 0.232 | 0.251 / 0.487 |
| 4       |                 |               | 0.178 / 0.248 | 0.232 / 0.421 |
| 8       |                 |               | 0.241 / 0.388 | 0.234 / 0.668 |

The GPU decode is slower up to 7 players and as fast at 8, its p99 worse at every size: copying both outputs costs
less than its kernel launches and its own copy **(deduction)**. The decode stays on the CPU.

## The results handed on finished

Each app `-sim` on `20261112-125832_measure_v2`, 60 s after 3 s of play, its settings file, before (0d842a69) and after
(4af51883) the producers hand on finished items to the readers outside the package, 2026-11-19, mean / p95 ms
(`c_probe.py`, not committed) **(seen)**. One run each.

| What                          | low_flow before | low_flow after | deep_flow before | deep_flow after |
|-------------------------------|-----------------|----------------|------------------|-----------------|
| GPU view                      | 2.81 / 5.86     | 2.87 / 5.92    | 0.19 / 0.19      | 0.19 / 0.19     |
| Capture latency               | 48.05 / 57.64   | 47.93 / 57.02  | 45.36 / 59.52    | 46.06 / 59.76   |
| Pose latency RAW              | 47.15 / 55.29   | 47.30 / 55.31  | 71.70 / 91.93    | 69.07 / 80.79   |
| Pose latency SMOOTH           | 49.95 / 58.43   | 50.05 / 58.36  | 74.99 / 96.42    | 72.22 / 84.55   |
| Render update                 | 4.67 / 8.36     | 4.66 / 8.36    | 9.76 / 28.25     | 8.96 / 23.32    |
| Wait pose step                | 0.24 / 0.43     | 0.04 / 0.18    | 0.55 / 1.37      | 0.04 / 0.11     |
| Wait upload (a frame queued)  | 0.50 / 0.91     | 0.48 / 0.88    | 2.33 / 11.95     | 2.86 / 13.12    |
| Wait upload finished          |                 | 0.48 / 0.90    |                  | 0.56 / 1.37     |
| Masks unsynced (share)        | 0.09            | 0.05           |                  |                 |

- low_flow's GPU view stays at 2.9 ms with the masks finished: the mask's wait is not what it costs **(seen)**
- The capture latency grows by at most the uploader's new wait, as expected **(seen)**; a frame waits about 0.5 ms
  longer in the uploader's queue, behind that wait **(seen)**
- The frame source's queue wait falls to 0.04 ms now the bang carries only capture times **(seen)**; why it was
  0.24 to 0.55 ms before is not known
- deep_flow's pose latency and render update fall at p95 by 11 and 5 ms; whether that is the change or a run's
  spread is not known from one run **(deduction)**


## RVM on the OAK4

A probe outside the repository (`F:\_scratch\rvm_oak4`, not committed), 2026-12-02: B1's graph exported in FP32 at a
fixed 600x800 crop, batch 1, with a division by 255 in front so it takes the crop's bytes, compiled for RVC4 in
Luxonis's modelconverter image (SNPE 2.41.0); the OAK4 on USB, depthai 3.12.2, the network on the pose network's
clock profile (`sustained_high_performance`). Each player's memory loops on the device: a `Script` takes the network's
output, sends `r1o`..`r4o` back as `r1i`..`r4i` (NHWC, as the archive takes them) and the matte to the host.

The model alone, the 200 LowMeasure crops of "The mask at the crop's size" sent one at a time, each matte against the
PC's dynamic engine on the same crops in order, its memory carried; the node's time is depthai's pipeline debugging,
its main loop less its waits and sends **(seen)**:

| Archive                                | Network node ms | Round trip mean / p99 ms | Matte off the PC's, mean / p99.9 / max | Pixels across 0.5 |
|----------------------------------------|-----------------|--------------------------|----------------------------------------|-------------------|
| FP16, the whole graph                  | 61.1            | 96.1 / 119.0             | 0.0003 / 0.031 / 0.127                 | 0.035 %           |
| w8a16, the whole graph, default clocks | 62.4            | 92.8 / 106.5             | 0.21 / 0.996 / 1.0                     | 18.9 %            |
| FP16, the network alone at 480x640     | 29.1            | 38.0                     |                                        |                   |
| FP16, the whole graph, no state io     | 61.8            | 75.9                     |                                        |                   |

- FP16 is as close to the FP32 graph (ONNX Runtime) as the PC's FP16 engine is: 0.0002 / 0.019 and 0.0002 / 0.025,
  mean / p99.9 **(seen)**; the memory looped on the device holds over the 200 frames
- The network takes half the time; the resize of the crop to 480x640 and the refiner at 600x800 the other half
  (61.8 against 29.1 ms) **(seen)**. The state io costs nothing measurable (61.1 against 61.8) **(seen)**
- w8a16 (8-bit weights, 16-bit activations, calibrated on 40 of the crops with their states, each state's input and
  output sharing one encoding in [-1, 1] so the loop passes their raw values) is barely faster than FP16 on the same
  clocks (62.4 against 66.2 ms) and its mattes are wrong **(seen)**: quantizing is not where the time goes
  **(deduction)**, and its accuracy was not pursued. The clock profile takes FP16 from 66.2 to 61.1 ms **(seen)**
- Fed at 50 fps (400 crops) with the memory looped, FP16 hands on 13.1 mattes a second, 131 ms after the send at the
  median, 155 at p99; its period, 77 ms, is the network's 60 and about 17 for the loop **(deduction)**

Beside the pose stages: `scripts/oak4_probe.py` feeding `20261201-210819_LowMeasure` at 50 fps, the pose stages
(YOLOv8n, the tracker, RTMPose-l w8a16) on every frame, `CAMERA`, 30 s after 10 s, two runs each. With RVM the crop
`Script` also cuts the first player's crop at 600x800 on the pose crop's box for a second `ImageManip`, whose inputs
keep the newest only, so RVM never holds the camera pipeline up; RVM FP16 runs on it, its memory looped as above **(seen)**:

| Measure                            | Alone, run 1 | Alone, run 2 | With RVM, run 1 | With RVM, run 2 |
|------------------------------------|--------------|--------------|-----------------|-----------------|
| Frames back of 2000                | 2000         | 1999         | 2000            | 2000            |
| Messages a second                  | 50.00        | 49.97        | 49.03           | 49.23           |
| Messages joined of 2000            | 2000         | 1999         | 1962            | 1968            |
| Clips, crops, poses dropped        | 0            | 1            | 0               | 0               |
| YOLO boxes arrival median / p95 ms | 21.4 / 34.3  | 23.4 / 37.0  | 67.0 / 96.3     | 66.9 / 94.4     |
| Pose arrival median / p95 ms       | 20.7 / 34.0  | 23.6 / 37.9  | 80.4 / 114.8    | 81.6 / 114.8    |
| Mattes a second                    |              |              | 10.97           | 11.00           |
| Matte arrival median / p95 ms      |              |              | 142.6 / 161.9   | 142.0 / 164.1   |
| Camera CPU mean / highest          | 23 / 29 %    | 24 / 28 %    | 40 / 45 %       | 40 / 45 %       |

- RVM shares the NPU with the camera pipeline: the poses arrive 57 ms later at the median, and 32 to 38 frames a run lose their
  message (crop list and poses) **(seen)**; the camera pipeline's models wait behind RVM's 60 ms runs **(deduction)**
- RVM hands on a matte for one frame in 4.5, 142 ms after its capture **(seen)**
- The arrivals are from the send of a fed frame, as the camera pipeline's figures in [OAK4.md](../camera/oak4/OAK4.md) are


## Boxes and masks on the OAK4

A probe outside the repository (`F:\_scratch\seg_oak4`, not committed), 2026-12-02: instance-segmentation models in
place of the camera's YOLOv8n, each at 640x512, compiled for RVC4 in Luxonis's modelconverter image (SNPE 2.41.0), FP16
and w8a16 (8-bit weights, 16-bit activations, calibrated on 40 LowMeasure frames); the OAK4 on USB, depthai 3.12.2,
the networks on the pose network's clock profile (`sustained_high_performance`).

- YOLO26n-seg and YOLO26s-seg (Ultralytics' COCO weights, AGPL-3.0), exported with the one-to-one (NMS-free) head and
  the outputs of Luxonis's tools-cli (`output_yolo26`, `output_masks`, `protos_output`), so the device's
  `DetectionParser` decodes them: its `ImgDetections` carry the boxes, which the device's tracker takes as YOLOv8n's,
  and a mask, an index map (each pixel its detection's number, 255 none) at the input's 640x512, 320 KB a frame
- RTMDet-Ins tiny (OpenMMLab's COCO weights, Apache 2.0), exported without its NMS and its per-instance dynamic
  convolution, which `DetectionParser` does not run: its raw outputs (3.4 MB a frame) are decoded on the PC as mmdet's
  `RTMDetInsHead` does, so it is timed alone and not in the camera pipeline

The models alone, 400 LowMeasure frames (from 400 after the in marker: the player in view, arms moving) sent one at a
time and stretched on the device as the camera pipeline's `add_detector` does; the node times are depthai's pipeline debugging,
a node's main loop less its waits and sends **(seen)**:

| Archive                          | Network ms | Parser ms | Round trip mean / p99 ms | Frames with the player of 400 |
|----------------------------------|------------|-----------|--------------------------|-------------------------------|
| YOLOv8n (today's, through HubAI) | 1.70       | 0.30      | 15.9 / 23.2              | 400                           |
| YOLO26n-seg FP16                 | 5.90       | 2.28      | 24.0 / 29.7              | 400                           |
| YOLO26n-seg w8a16                | 6.55       | 1.59      | 23.9 / 27.8              | 400                           |
| YOLO26s-seg FP16                 | 8.74       | 2.29      | 26.7 / 29.8              | 399                           |
| YOLO26s-seg w8a16                | 8.01       | 1.12      | 24.8 / 30.4              | 400                           |
| RTMDet-Ins tiny FP16             | 10.85      | on the PC | 39.6 / 43.4              | 400                           |
| RTMDet-Ins tiny w8a16            | 9.52       | on the PC | 36.8 / 41.0              | 98                            |

- The segmentation models cost 4 to 7 ms more on the NPU than YOLOv8n, and their parser, which builds the mask, 1 to 2
  ms more **(seen)**
- w8a16 is no faster than FP16 for YOLO26n and 0.7 ms faster for YOLO26s **(seen)**
- RTMDet-Ins w8a16 finds the player in 98 frames of 400: its scores do not hold the quantization **(seen)**; not pursued
- The round trip holds the 2.4 MB frame's send over USB, about 8 ms (the `XLinkIn` node) **(seen)**

In the camera pipeline: `scripts/oak4_probe.py` feeding `20261201-210819_LowMeasure` at 50 fps, the pose stages (the detector,
the tracker, RTMPose-l w8a16) on every frame, `CAMERA`, 30 s after 10 s, two runs each, today's camera pipeline alike in the
same hour; the detector's `ImgDetections` also go to the host, where each one's arrival is its mask's **(seen)**:

| Detector, run        | Clips, crops, poses dropped | Boxes median / p95 ms | Mask median / p95 ms | Poses median / p95 ms | Camera CPU mean / highest |
|----------------------|-----------------------------|-----------------------|----------------------|-----------------------|---------------------------|
| YOLOv8n, 1           | 0                           | 16.5 / 30.0           |                      | 20.9 / 33.6           | 22 / 24 %                 |
| YOLOv8n, 2           | 0                           | 17.3 / 33.7           |                      | 21.7 / 37.5           | 22 / 25 %                 |
| YOLO26n-seg FP16, 1  | 0                           | 29.2 / 47.0           | 28.1 / 45.4          | 24.7 / 39.4           | 30 / 38 %                 |
| YOLO26n-seg FP16, 2  | 16                          | 29.8 / 45.5           | 28.5 / 43.8          | 24.8 / 37.6           | 28 / 34 %                 |
| YOLO26n-seg w8a16, 1 | 0                           | 30.3 / 45.3           | 28.8 / 43.2          | 24.1 / 36.2           | 29 / 34 %                 |
| YOLO26n-seg w8a16, 2 | 0                           | 30.7 / 48.7           | 28.9 / 46.9          | 24.7 / 41.8           | 29 / 32 %                 |
| YOLO26s-seg FP16, 1  | 0                           | 33.7 / 47.7           | 32.4 / 46.8          | 21.6 / 36.3           | 32 / 38 %                 |
| YOLO26s-seg FP16, 2  | 0                           | 32.9 / 46.8           | 31.7 / 45.6          | 20.7 / 35.8           | 30 / 34 %                 |
| YOLO26s-seg w8a16, 1 | 0                           | 32.8 / 47.1           | 31.8 / 45.7          | 25.8 / 41.7           | 32 / 37 %                 |
| YOLO26s-seg w8a16, 2 | 0                           | 34.8 / 48.1           | 33.5 / 46.9          | 24.4 / 41.9           | 34 / 39 %                 |

- Every frame's mask arrives, 50 a second, 12 to 17 ms after today's boxes at the median **(seen)**
- The poses arrive at most 4 ms later than today's at the median **(seen)**; the tracker, the crops and the pose model
  run while the mask goes over USB **(deduction)**
- The camera's CPU rises from 22 % to 28 to 34 % **(seen)**; YOLO26n without its mask raises it nearly as much ("A
  faster people finder on the camera: the probe"), so the mask is not what costs it **(deduction)**
- One run of ten dropped 16 frames in one burst **(seen)**
- The arrivals are from the send of a fed frame, as in "RVM on the OAK4"

The masks against the PC's RVM: low_flow's dynamic engine on a fixed 600x800 crop of the same 400 frames (their full
height, centered on the player's mean box), in order, its memory carried; each model's mask of its most confident
person brought to the frame's size (nearest) and cut alike. Against RVM's matte over 0.5: the IoU, the edge distance
(from each mask's edge to the other's, both ways averaged, in the crop's pixels), the band (the pixels within 8 px of
RVM's edge) and the share of it where the two disagree, and the band error, the mean |mask - RVM's matte| in the band.
The boxes against YOLOv8n's on the same frames, the most confident person's **(seen)**:

| Model                 | IoU mean / lowest | Edge px mean / p95 | Band disagrees | Band error | Box IoU with YOLOv8n mean / lowest | Player missed |
|-----------------------|-------------------|--------------------|----------------|------------|------------------------------------|---------------|
| YOLO26n-seg FP16      | 0.891 / 0.715     | 3.96 / 9.25        | 18.9 %         | 0.182      | 0.956 / 0.789                      | 0             |
| YOLO26n-seg w8a16     | 0.885 / 0.716     | 4.20 / 8.50        | 19.9 %         | 0.191      | 0.951 / 0.787                      | 0             |
| YOLO26s-seg FP16      | 0.893 / 0.795     | 3.95 / 9.76        | 19.0 %         | 0.183      | 0.961 / 0.729                      | 1             |
| YOLO26s-seg w8a16     | 0.894 / 0.791     | 3.92 / 9.64        | 18.8 %         | 0.181      | 0.957 / 0.725                      | 0             |
| RTMDet-Ins tiny FP16  | 0.923 / 0.728     | 2.70 / 8.39        | 12.2 %         | 0.136      | 0.954 / 0.784                      | 0             |
| RTMDet-Ins tiny w8a16 | 0.865 / 0.663     | 7.32 / 15.28       | 22.9 %         | 0.239      | 0.847 / 0.573                      | 302           |

- YOLO26s's masks are no closer to RVM's than YOLO26n's on average; its lowest IoU is higher (0.79 against 0.72)
  **(seen)**
- RTMDet-Ins FP16 is the closest to RVM, its edge 1.3 px nearer **(seen)**; its mask features are at 1/8 against
  YOLO26's prototypes at 1/4, so its per-instance convolution, not the resolution, gives the better edge **(deduction)**
- The boxes agree with YOLOv8n's at 0.95 to 0.96 IoU **(seen)**

The mask's edge on the PC: He's guided filter, the color crop its guide (eps 0.001), on the mask brought to the crop's
size (bilinear), held against RVM as above; its GPU time on the 4090 on one crop, 300 runs after 50, as a captured
CUDA graph and eager (its kernels launched from Python) **(seen)**:

| Mask, filter                     | IoU mean / lowest | Edge px mean / p95 | Band disagrees | Band error | GPU ms graph / eager |
|----------------------------------|-------------------|--------------------|----------------|------------|----------------------|
| YOLO26n-seg FP16, none           | 0.891 / 0.715     | 3.96 / 9.25        | 18.9 %         | 0.182      |                      |
| YOLO26n-seg FP16, radius 4       | 0.904 / 0.723     | 3.61 / 9.20        | 16.1 %         | 0.174      |                      |
| YOLO26n-seg FP16, radius 8       | 0.912 / 0.729     | 3.34 / 8.93        | 14.3 %         | 0.184      | 0.83 / 1.08          |
| YOLO26n-seg FP16, radius 16      | 0.917 / 0.729     | 3.15 / 8.70        | 13.3 %         | 0.208      |                      |
| YOLO26n-seg FP16, radius 8, 1/4  | 0.914 / 0.731     | 3.28 / 8.85        | 13.9 %         | 0.187      | 0.12 / 0.70          |
| YOLO26s-seg FP16, radius 8       | 0.915 / 0.817     | 3.31 / 9.07        | 14.3 %         | 0.184      |                      |
| RTMDet-Ins tiny FP16, none       | 0.923 / 0.728     | 2.70 / 8.39        | 12.2 %         | 0.136      |                      |
| RTMDet-Ins tiny FP16, radius 8   | 0.934 / 0.734     | 2.60 / 8.50        | 9.9 %          | 0.155      |                      |

- The filter moves the binary edge onto the picture's: at radius 8 the band's disagreement falls from 18.9 to 14.3 %
  and the edge comes 0.6 px nearer **(seen)**; its soft edge is no nearer RVM's matte (band error 0.18 either way)
  **(seen)**: the filter's alpha spreads over its radius, RVM's over the hair and the motion blur **(deduction)**
- The fast guided filter (its coefficients at 1/4, radius 2, brought up bilinearly) holds the same and takes 0.12 ms
  on the GPU; eager, its kernel launches take 0.7 ms **(seen)**

## low_flow's mask from the camera: the probe

Step F1 of [PERCEPTION_PLAN.md](PERCEPTION_PLAN.md), outside the repository (`F:\_scratch\seg_oak4\f1`, not committed),
2026-12-02: YOLO26n-seg FP16 and w8a16 as compiled for "Boxes and masks on the OAK4", against the PC's RVM and the
camera's YOLOv8n. Each recording is fed to the OAK4 in order at 50 fps, as the camera pipeline's `add_detector` and `add_tracker`
build the detector and the tracker (confidence 0.5, overlap 0.5, the network's input not blocking, the tracker's
lifespan 2 s in frames). The network drops up to 2.2 % of the frames at 50 fps, with either model **(seen)**.

### The mask's edge from frame to frame

All 1734 frames of `20261201-210819_LowMeasure`, in E's fixed 600x800 crop; RVM is low_flow's engine on the same
crops in order, its memory carried. A frame has the player when RVM's mask covers at least 0.5 % of the crop and the
model's box lies in it: 1058 frames (w8a16), 1080 (FP16). Over each pair of consecutive frames that both have the
player and a mask: the edge distance between the two masks (both ways averaged, crop px) and the share of the pixels
within 8 px of either edge that flip. Guided is E's filter, radius 8 at 1/4 size, the color crop its guide **(seen)**:

| Mask, pairs               | Edge px mean / p95 / p99 | Flip mean / p95 |
|---------------------------|--------------------------|-----------------|
| YOLO26n-seg w8a16, 1014   | 2.09 / 5.36 / 7.39       | 11.4 / 22.8 %   |
| YOLO26n-seg w8a16, guided | 1.90 / 4.96 / 6.92       | 10.7 / 22.0 %   |
| RVM, the same pairs       | 1.30 / 3.87 / 4.51       | 7.8 / 18.7 %    |
| YOLO26n-seg FP16, 1049    | 2.11 / 5.42 / 7.40       | 11.4 / 23.0 %   |
| YOLO26n-seg FP16, guided  | 1.91 / 4.98 / 7.21       | 10.7 / 22.1 %   |
| RVM, the same pairs       | 1.31 / 3.89 / 4.57       | 7.9 / 18.8 %    |

- YOLO26n's edge moves 0.8 px more a frame than RVM's at the mean and 1.5 px more at the p95; the guided filter takes
  0.2 px of it away at the mean and 0.4 px at the p95 **(seen)**
- The pairs hold the player's own motion, the same for both masks; the difference is the masks' **(deduction)**
- In 3 frames of the 1058 the whole player is missing from YOLO26n's mask for one frame, mid-scene (146, 812, 1195
  w8a16; 319, 351, 1195 FP16); 17 more are the player leaving the crop **(seen)**
- FP16 and w8a16 do not differ **(seen)**

### Limbs missing from the mask

The same frames: the parts of RVM's mask that YOLO26n's raw mask lacks, opened by 5 px so the edge's slivers go; a
frame misses a limb when one part is at least 2 % (or 5 %) of RVM's mask. The frames at 5 % grouped into events
(flagged frames at most 3 apart) and each judged by eye on its worst frame (`F:\_scratch\seg_oak4\f1\worst\`):

| Mask              | Frames, part >= 2 % | Frames, part >= 5 % | Events at 5 % |
|-------------------|---------------------|---------------------|---------------|
| YOLO26n-seg w8a16 | 226                 | 58                  | 10            |
| w8a16, guided     | 196                 | 57                  |               |
| YOLO26n-seg FP16  | 225                 | 66                  |               |
| FP16, guided      | 205                 | 65                  |               |

- Of the 10 events, 3 are a body part YOLO26n's mask lacks (12 frames): both forearms held out (395 to 403), an arm
  swinging (736, 737), the back of a player turning (1404 to 1410), each 9 to 11 % of the mask **(seen, by eye)**
- The other 7 (46 frames) are RVM's matte reaching onto the black couch or the floor beside the black clothes, where
  YOLO26n's mask is right **(seen, by eye)**; the counts against RVM hold both **(seen)**

### The tracker's ids with YOLO26n's boxes

`20260924-161443_3_person_long`, camera 0, from chunk 032, scaled to 992x800, 1831 frames, two or three players, as
camera topic I fed it; the recording's 23 fps fed at 50, so a fed frame holds 2.2 times the motion of a live one.
Per run: tracks made (births; ids are reused), re-ids (a birth on a player who had a track within the last 2 s: the
player lost and given a new id), doubles (frames where two tracks sit on one player, IoU at least 0.7, and the
longest stretch), jumps (a tracked box leaving its last box for another player's), and the LOST stretches (median and
longest in frames; 100 is the lifespan, the player gone) **(seen)**:

| Boxes, run                          | Frames back | Tracks | Re-ids | Doubles, longest | Jumps | Lost stretches, median / longest |
|-------------------------------------|-------------|--------|--------|------------------|-------|----------------------------------|
| YOLOv8n, 1                          | 1831        | 33     | 21     | 0                | 0     | 98, 1 / 100                      |
| YOLOv8n, 2                          | 1827        | 33     | 21     | 0                | 0     | 98, 1 / 100                      |
| YOLO26n-seg w8a16, 1                | 1791        | 41     | 24     | 480, 156         | 0     | 170, 2 / 111                     |
| YOLO26n-seg w8a16, 2                | 1817        | 39     | 23     | 547, 272         | 0     | 179, 2 / 105                     |
| YOLO26n-seg FP16, 1                 | 1830        | 32     | 14     | 28, 20           | 0     | 82, 1 / 100                      |
| YOLO26n-seg FP16, 2                 | 1813        | 32     | 14     | 28, 20           | 0     | 81, 1 / 105                      |
| YOLO26n-seg w8a16, 1, NMS on the PC | 1791        | 22     | 11     | 0                | 0     | 67, 1 / 105                      |
| YOLO26n-seg w8a16, 2, NMS on the PC | 1817        | 22     | 12     | 0                | 0     | 68, 1 / 105                      |
| YOLO26n-seg FP16, 1, NMS on the PC  | 1830        | 20     | 7      | 0                | 0     | 74, 1 / 100                      |

- The device's `DetectionParser` runs no NMS on YOLO26n's output (its archive's subtype `yolo26`, the one-to-one
  head): 10 to 16 frames a run hold two boxes on one player, overlapping 0.78 to 0.99 **(seen)**; each births a second
  track, which the tracker keeps beside the first, the two taking the player's box in turns, up to 5 s **(seen)**
- With NMS at the app's overlap 0.5 on the PC, the device's tracker fed the boxes from the PC (the same tracker
  settings; fed YOLOv8n's boxes or YOLO26n's without NMS, it gives the camera pipeline's numbers exactly), YOLO26n makes 20 to
  22 tracks against YOLOv8n's 33, 7 to 12 re-ids against 21, and no doubles **(seen)**
- No run has a jump **(seen)**

The players each model finds and the other does not, per frame, boxes matched by IoU at least 0.3; 16 of them judged
by eye, all players: half hidden behind another, near the camera, far off, or an arm raised **(seen)**:

| Boxes                            | Players only YOLO26n has, frames | Players only YOLOv8n has, frames |
|----------------------------------|----------------------------------|----------------------------------|
| YOLO26n-seg w8a16, NMS on the PC | 220, 211                         | 89, 89                           |
| YOLO26n-seg FP16, NMS on the PC  | 211, 204                         | 84, 84                           |

## low_flow's mask from the camera: the build

Steps F2 and F3 of [PERCEPTION_PLAN.md](PERCEPTION_PLAN.md) in the app, 2026-12-02: low_flow `-sim` with `replay` off,
the OAK4 fed `20261201-210819_LowMeasure` at 50 fps by the Player, the settings file's values but the recorder off and the
window not full screen, 30 s after 10 s, by a probe outside the repository (`F:\_scratch\seg_oak4\f4\run.py`, not
committed). Three routes: `CAMERA` (YOLO26n-seg w8a16, its masks through `CameraSegmenter`), today's `CAMERA` as before
F (YOLOv8n on the camera, RVM on the PC), and `PC` (the PC's YOLO, its pose model on every other frame, RVM). The
arrivals are from the send of a fed frame to the hand-over: the camera's masks (`LowFlowCameraPipeline.add_masks_callback`), the players'
masks after the filter or RVM (the segmentation callback), and the poses with points (perception's pose set). The masks'
step is its thread's time per batch, the upload of the camera's mask, the filter and the wait for the GPU **(seen)**:

| Route, run    | Camera's mask median / p95 ms | Mask median / p95 ms | Poses median / p95 ms | Frames with a mask / poses | Camera CPU mean / highest | Mask step median / p95 ms |
|---------------|-------------------------------|----------------------|-----------------------|----------------------------|---------------------------|---------------------------|
| `CAMERA`, 1   | 34.1 / 37.5                   | 35.9 / 44.3          | 19.0 / 25.3           | 916 / 1126                 | 31 / 36 %                 | 1.1 / 5.0                 |
| `CAMERA`, 2   | 29.0 / 35.0                   | 31.9 / 38.6          | 26.2 / 27.4           | 893 / 1104                 | 27 / 37 %                 | 1.1 / 3.6                 |
| `CAMERA`, 3   | 34.1 / 38.1                   | 36.0 / 45.4          | 18.7 / 22.5           | 940 / 1150                 | 29 / 35 %                 | 1.1 / 5.8                 |
| Today's, 1    |                               | 18.8 / 25.1          | 19.4 / 22.4           | 1097 / 1117                | 21 / 24 %                 | 4.8 / 10.0 (RVM)          |
| Today's, 2    |                               | 18.8 / 25.0          | 21.2 / 26.2           | 1124 / 1141                | 20 / 25 %                 | 4.9 / 10.7 (RVM)          |
| `PC`, 1       |                               | 23.0 / 30.2          | 23.6 / 29.4           | 1293 / 647                 | 5 / 7 %                   | 8.7 / 13.9 (RVM)          |
| `PC`, 2       |                               | 23.0 / 29.1          | 23.8 / 28.1           | 1288 / 645                 | 5 / 9 %                   | 8.8 / 14.2 (RVM)          |

Dropped in the runs, by stage **(seen)**:

| Route, run  | Dropped                                                                                   |
|-------------|-------------------------------------------------------------------------------------------|
| `CAMERA`, 1 | SerialUploader 6, board perception frames 6                                               |
| `CAMERA`, 2 | SerialUploader 8, Perception 3, board perception frames 8                                 |
| `CAMERA`, 3 | SerialUploader 6, Perception 1, board perception frames 1                                 |
| Today's, 1  | PersonSegmenter 19, SerialUploader 8, board perception frames 9                           |
| Today's, 2  | PersonSegmenter 16, SerialUploader 9, board perception frames 5, five others 1 each       |
| `PC`, 1     | PersonSegmenter 4, PersonDetector 2, SerialUploader 1, PoseDetector 1                     |
| `PC`, 2     | PersonSegmenter 7, SerialUploader 4, PersonDetector 2, PoseDetector 1                     |

- The players' masks come 13 to 17 ms after RVM's on today's camera pipeline at the median **(seen)**: the camera's mask waits on
  the camera for the suppression and the tracker, and goes over USB at 640x512 **(deduction)**; its filter adds 2 to 3 ms
- The poses arrive as on today's camera pipeline: 19 to 26 ms against 19 to 21 at the median **(seen)**
- The camera's CPU rises from 20 to 21 % to 27 to 31 % at the mean **(seen)**, as in the probe
- No mask went missing: `CameraSegmenter` counted none in any run **(seen)**. Run 3 counted the players the tracker found
  and the camera picked, frame by frame: 946, each in its frame's mask **(seen)**. The frames with poses and no mask are
  of a player the tracker had lost, posed around the last pose **(deduction)**; RVM masks those too
- `CameraSegmenter` drops nothing, as RVM's `PersonSegmenter` does (16 to 19 a run), its step taking 1.1 ms against 4.8
  **(seen)**
- Its filter launched kernel by kernel took 6.2 to 7.2 ms a batch at the median in the app, its masks 37.5 to 43.1 ms
  after the send, in three runs of the same setup (not in the table), where alone it takes 0.7 ms ("Boxes and masks on
  the OAK4"); captured as one CUDA graph (`MaskGraph`), 1.1 ms. Its many small kernels waited on the other threads
  between them, which a graph launches at once **(deduction)**. The graph's GPU time in the app is 0.9 to 1.0 ms at the
  median, 2.5 to 5.0 at the p95, beside the render's work **(seen)**

`CAMERA` once on white_space's `20260924-161443_3_person_long`, camera 0, from chunk 032, 992x800, 1831 frames, as
"The tracker's ids with YOLO26n's boxes" fed it, at 50 fps, `max_players` 3, the rest as above, the whole feed **(seen)**:

| Measure                                     | Value                     |
|---------------------------------------------|---------------------------|
| Tracklet messages of 1831 frames            | 1831                      |
| Tracks made                                 | 13                        |
| Frames with two tracks on one player        | 0                         |
| Players found and picked / in their mask    | 1741 / 1741               |
| Camera's mask median / p95 ms               | 21.5 / 28.1               |
| Mask median / p95 ms                        | 25.9 / 35.6               |
| Poses median / p95 ms                       | 23.8 / 30.6               |
| Camera CPU mean / highest                   | 26 / 43 %                 |
| Mask step median / p95 ms                   | 1.6 / 7.5                 |
| Dropped: uploader, board, Perception        | 21, 6, 1                  |

- With the suppression on the camera no frame holds two tracks on one player, and the feed makes 13 tracks, against 33
  with YOLOv8n and 20 to 22 with the suppression on the PC in the probe **(seen)**; tracks here count a track's start,
  the probe's its births, the same thing **(deduction)**

## A faster people finder on the camera: the probe

The probe before the switch, outside the repository (`F:\_scratch\yolo26_det`, not committed),
2026-12-02: YOLO26n detection (Ultralytics' COCO weights, the one-to-one head, the `output_yolo26` output alone) exported
and compiled as YOLO26n-seg was in "Boxes and masks on the OAK4", 640x512, FP16 and w8a16, the networks on
`sustained_high_performance`. Its parser runs no NMS, so in the camera pipeline and the tracker's feed the repository's suppression
(`add_nms`, overlap 0.5) runs on the camera between the parser and the tracker, as `add_pose_pipeline` puts it. Every row
of a table was measured in the same hour.

Alone on the NPU, as in "Boxes and masks on the OAK4": 400 LowMeasure frames sent one at a time **(seen)**:

| Archive           | Network ms | Parser ms | Round trip mean / p99 ms | Frames with the player of 400 |
|-------------------|------------|-----------|--------------------------|-------------------------------|
| YOLOv8n           | 1.66       | 0.31      | 15.0 / 20.7              | 400                           |
| YOLO26n FP16      | 5.13       | 0.32      | 19.3 / 24.4              | 399                           |
| YOLO26n w8a16     | 5.76       | 0.28      | 19.7 / 24.6              | 400                           |
| YOLO26n-seg FP16  | 6.54       | 1.66      | 24.4 / 30.9              | 400                           |
| YOLO26n-seg w8a16 | 5.94       | 1.62      | 23.8 / 27.2              | 400                           |

- Without its mask head YOLO26n's network is 0.2 to 1.4 ms faster and its parser 1.3 ms; the network stays 3.5 to 4
  ms slower than YOLOv8n's, its round trip 4.3 to 4.7 ms longer **(seen)**

In the camera pipeline, as in "Boxes and masks on the OAK4": the pose stages fed `20261201-210819_LowMeasure` at 50 fps, interval 1,
30 s after 10 s, YOLOv8n's camera pipeline as it is; "no NMS" leaves the suppression out, to time it. Frames with a player are
those the tracker found and the camera picked **(seen)**:

| Detector, run          | Dropped | Boxes median / p95 ms | Poses median / p95 ms | Frames with a player | Camera CPU mean / highest |
|------------------------|---------|-----------------------|-----------------------|----------------------|---------------------------|
| YOLOv8n, 1             | 0       | 16.9 / 34.1           | 21.3 / 36.9           | 1108                 | 20 / 24 %                 |
| YOLOv8n, 2             | 0       | 24.6 / 36.2           | 21.3 / 35.1           | 1108                 | 23 / 27 %                 |
| YOLOv8n, 3             | 0       | 16.2 / 32.8           | 20.6 / 35.0           | 1108                 | 19 / 23 %                 |
| YOLOv8n, 4             | 0       | 25.1 / 34.2           | 23.7 / 33.5           | 1108                 | 23 / 27 %                 |
| YOLO26n FP16, 1        | 0       | 27.2 / 36.6           | 21.1 / 33.2           | 1083                 | 26 / 30 %                 |
| YOLO26n FP16, 2        | 0       | 27.1 / 41.1           | 21.3 / 34.8           | 1083                 | 26 / 30 %                 |
| YOLO26n w8a16, 1       | 0       | 26.8 / 38.4           | 20.6 / 32.6           | 1093                 | 30 / 34 %                 |
| YOLO26n w8a16, 2       | 1       | 26.7 / 40.8           | 20.7 / 36.0           | 1092                 | 28 / 32 %                 |
| YOLO26n FP16, no NMS 1 | 0       | 26.5 / 38.1           | 20.8 / 33.7           | 1083                 | 27 / 31 %                 |
| YOLO26n FP16, no NMS 2 | 0       | 26.9 / 36.6           | 21.0 / 32.8           | 1083                 | 26 / 32 %                 |

- YOLO26n's boxes come at 27 ms at the median in all six runs; YOLOv8n's at 16 to 17 ms in two runs and at 25 in the
  other two **(seen)**, a difference between runs whose cause is not known; read alike on the host straight off the
  parser (or the suppression) they are 15.5 to 21.9 ms against 25.6 to 26.6 **(seen)**
- YOLO26n-seg's boxes came at 29 to 31 ms in the same camera pipeline, another hour ("Boxes and masks on the OAK4") **(seen)**
- The suppression on the camera costs at most 0.5 ms at the median **(seen)**
- The poses arrive as with YOLOv8n, 20.6 to 21.3 ms against 20.6 to 23.7 **(seen)**
- The camera's CPU rises from 19 to 23 % to 26 to 30 % at the mean, without a mask **(seen)**
- YOLO26n's camera pipeline finds the player in 1083 to 1093 frames, YOLOv8n's in 1108 **(seen)**

Through the device's tracker, as in "The tracker's ids with YOLO26n's boxes": `3_person_long`, camera 0, 1831 frames at
50 fps; YOLO26n-seg's rows are F1's, the suppression on the PC **(seen)**:

| Boxes, run                         | Frames back | Tracks | Re-ids | Doubles, longest | Jumps | Lost stretches, median / longest |
|------------------------------------|-------------|--------|--------|------------------|-------|----------------------------------|
| YOLOv8n                            | 1827        | 32     | 20     | 0                | 0     | 98, 1 / 100                      |
| YOLO26n FP16, 1                    | 1798        | 18     | 7      | 0                | 0     | 45, 1 / 106                      |
| YOLO26n FP16, 2                    | 1831        | 18     | 7      | 0                | 0     | 45, 1 / 100                      |
| YOLO26n w8a16, 1                   | 1831        | 18     | 7      | 0                | 0     | 55, 1 / 100                      |
| YOLO26n w8a16, 2                   | 1831        | 18     | 7      | 0                | 0     | 55, 1 / 100                      |
| YOLO26n-seg w8a16, NMS on the PC   | 1791        | 22     | 11     | 0                | 0     | 67, 1 / 105                      |
| YOLO26n-seg FP16, NMS on the PC    | 1830        | 20     | 7      | 0                | 0     | 74, 1 / 100                      |

The players one model finds and the other does not, per frame, boxes matched by IoU at least 0.3 (boxes, frames)
**(seen)**:

| YOLO26n, against             | Players only YOLO26n has | Players only the other has |
|------------------------------|--------------------------|----------------------------|
| FP16, YOLOv8n                | 239, 233                 | 42, 42                     |
| w8a16, YOLOv8n               | 237, 230                 | 50, 50                     |
| FP16, YOLO26n-seg FP16       | 108, 107                 | 39, 39                     |
| w8a16, YOLO26n-seg w8a16     | 97, 97                   | 46, 46                     |

- YOLO26n makes 18 tracks and 7 re-ids against YOLOv8n's 32 and 20, and holds no doubles with the suppression on the
  camera **(seen)**
- 16 of the frames against YOLOv8n judged by eye (FP16): the 8 only YOLO26n has are all players, far off, half hidden,
  near the camera or an arm raised; of the 8 only YOLOv8n has, 4 are players YOLO26n misses (one in the shadow at the
  edge, one with an arm raised, two standing in full view), 4 a narrow box on a dark shape beside a player, which the
  eye cannot decide **(seen, by eye)**

## YOLO26n on the camera beside the depth

The switch checked, 2026-12-02: deep_flow's camera pipeline as deep_flow runs it (the pose stages,
`CAMERA`, RTMPose-l, `P800`, flood light 1.0, the color sensor and the IMU on, Neural Depth at `NEURAL_480` beside it),
fed `20261201-190435_DeepMeasurement` at 50 fps by `scripts/oak4_probe.py` (`--live-sensor --live-depth`), 20 s after
10 s, USB. YOLO26n is the camera pipeline as built (w8a16, the suppression on the camera); YOLOv8n the camera pipeline before it, its archive
and no suppression `Script`, patched in memory by a probe outside the repository. The runs alternate in one half hour;
YOLO26n's run 0 was the first after low_flow had run on the camera. Arrivals are from the send, median / p95 ms; every
run has all 1500 frames back, all 1000 depth frames by their stamps, a pose for each of its 1000 frames with the player,
and no drop. Tracks are the device tracker's births over the whole feed **(seen)**:

| Detector, run | Frame       | Boxes       | Poses       | Depth       | Camera CPU mean / highest | Tracks |
|---------------|-------------|-------------|-------------|-------------|---------------------------|--------|
| YOLOv8n, 1    | 15.7 / 35.2 | 28.0 / 44.1 | 28.6 / 47.6 | 38.0 / 52.3 | 50 / 55 %                 | 3      |
| YOLOv8n, 2    | 14.4 / 30.7 | 25.2 / 42.2 | 27.1 / 42.2 | 36.2 / 50.8 | 52 / 57 %                 | 3      |
| YOLO26n, 0    | 22.7 / 47.1 | 37.3 / 64.6 | 33.5 / 58.6 | 41.4 / 60.5 | 56 / 62 %                 | 2      |
| YOLO26n, 1    | 15.5 / 35.5 | 32.5 / 54.0 | 28.6 / 48.7 | 41.0 / 56.6 | 59 / 62 %                 | 2      |
| YOLO26n, 2    | 14.7 / 38.2 | 30.8 / 56.3 | 27.0 / 51.7 | 36.1 / 53.1 | 61 / 64 %                 | 2      |

- The poses come as with YOLOv8n at the median, 27.0 to 28.6 ms in runs 1 and 2, their p95 1 to 10 ms later **(seen)**
- The boxes come 3 to 6 ms later, as alone on the NPU **(seen)**
- The depth comes at 36.1 to 41.0 ms against 36.2 to 38.0, within the spread its phase to the feed gives ("Beside Neural
  Depth" in [OAK4.md](../camera/oak4/OAK4.md#beside-neural-depth)) **(deduction)**
- The camera's CPU rises 7 to 9 points at the mean, to 59 to 61 % **(seen)**
- Run 0 is later in every stage; its cause is not known **(seen)**
- Every stage is later than in OAK4.md's runs of 2026-12-01 on `20261130-170746_DeepMeasurement` (poses 24.6, depth
  32.7, CPU 53 %) for both detectors; another recording and hour **(seen)**

low_flow `-sim` by the PC route, as in "low_flow's mask from the camera: the build" (`PC`, the OAK4 fed
`20261201-210819_LowMeasure`, 30 s after 10 s), the PC's YOLO26n at 640x512 (TensorRT, FP16), against that section's
`PC` run 1 with YOLOv8n **(seen)**:

| PC detector | Mask median / p95 ms | Poses median / p95 ms | Frames with a mask / poses | Camera CPU mean / highest | Dropped                                         |
|-------------|----------------------|-----------------------|----------------------------|---------------------------|-------------------------------------------------|
| YOLOv8n     | 23.0 / 30.2          | 23.6 / 29.4           | 1293 / 647                 | 5 / 7 %                   | PersonSegmenter 4, PersonDetector 2, 2 others 1 |
| YOLO26n     | 23.0 / 29.1          | 23.3 / 29.0           | 1321 / 662                 | 7 / 8 %                   | PersonSegmenter 2, PersonDetector 2             |

## YOLO26n-seg on the PC

A result and a time, 2026-12-03, on 6fbb1776 with the PC's mask decode: low_flow `-sim` with `replay` off and the
camera's poses (`CAMERA`), the OAK4 fed `20261201-210819_LowMeasure` for 40 s, its camera pipeline's YOLO26n-seg (w8a16) making
each frame's player masks; beside it, a probe outside the repository runs the PC's YOLO26n-seg at 640x512 (TensorRT,
FP16) on every uploaded image, the same straightened frame, and compares each player's camera mask with the PC's box
mask that overlaps it most. One run **(seen)**:

| Frames compared | Player masks | IoU mean / median / p5 | Players the PC missed | Detector median / p95 ms | Of it the masks median / p95 ms |
|-----------------|--------------|------------------------|-----------------------|--------------------------|---------------------------------|
| 1514 of 1515    | 1092         | 0.918 / 0.922 / 0.863  | 1                     | 7.29 / 11.53             | 1.49 / 5.07                     |

- The mirrored PC mask's IoU is 0.394: both are the frame the same way round **(seen)**
- The 8 % between them is the two precisions (the camera's w8a16, the PC's FP16) and the parsers' resampling of the
  logits, not measured apart **(deduction)**
- The masks' p95 of 5 ms is the wait for the stream at their read back **(deduction)**

## The camera pipeline against the PC's

`scripts/perception_parity.py`, 2026-12-03: all 1734 frames of `20261201-210819_LowMeasure` fed to the OAK4 at 50 fps
(USB, its models w8a16), the camera pipeline straightened on the camera, `max_players` 1; every frame its tracker ran on then
through the PC's stages on one thread, straightened as the uploader does it: the detector, `OcSortTracker`,
`PlayerSelector` and RTMPose-L (TensorRT FP16, low_flow's engines). Both sides on the modules' default settings. Boxes
pair at IoU 0.3 or more; keypoints count where scored 0.5 or more on both, apart in % of the crop's height. One run
each **(seen)**:

| Measure                                | `POSES_L` (YOLO26n)   | `POSES_MASKS_L` (YOLO26n-seg)      |
|----------------------------------------|-----------------------|------------------------------------|
| Frames compared                        | 1734                  | 1734                               |
| Box IoU mean / p5 / lowest             | 0.976 / 0.951 / 0.487 | 0.976 / 0.956 / 0.668              |
| Paired boxes                           | 1313                  | 1312                               |
| Boxes on the camera / PC alone         | 20 / 7                | 11 / 4                             |
| Paired boxes, status differs           | 3                     | 1                                  |
| Track partner changes                  | 0                     | 0                                  |
| Frames whose held slots differ         | 2                     | 5                                  |
| Players camera / PC                    | 1 / 1                 | 1 / 1                              |
| Frames with the player held            | 390 / 390             | 387 / 384                          |
| Player start / end apart, frames       | 1 / 1                 | 1 / 4                              |
| Keypoints, same crop, mean / p95 / max | 0.31 / 0.92 / 7.96    | 0.31 / 0.92 / 4.70                 |
| Keypoints, own crops, mean / p95 / max | 0.36 / 1.01 / 7.14    | 0.35 / 0.93 / 4.09                 |
| Mask IoU mean / p5 / lowest            |                       | 0.920 / 0.869 / 0.777 (281 frames) |
| Frames with a mask on one side         |                       | 6                                  |

- Same crop: the PC's RTMPose-L on the camera's own crop, so the two models alone; own crops: each side's crop of a
  player found on both, the camera's cut at the box of the tracklets before the frame, the PC's at its own
- A track is found in about 1310 frames; the player, picked from it by the enter gates, is held in about 390 **(seen)**
- `POSES_L` gave the same figures in two runs. `POSES_MASKS_L` dropped one tracklet, crop and pose message at its start
  in two runs of three, and its figures moved by a frame or a pose between runs (387 or 388 poses, slots differing in 5
  or 6 frames, the end 4 or 5 frames apart) **(seen)**
- The keypoints differ by a third of a percent of the crop's height at the mean, and the masks agree at 0.92 IoU, as the
  PC's own mask probe found ("YOLO26n-seg on the PC"); the camera's w8a16 against the PC's FP16 is the likely cause
  **(deduction)**

## The flow apps' perception wiring

The perception routes of the flow apps (LOW_FLOW.md, "The perception routes"), 2026-12-06: each app `-sim` as the launcher runs it,
its settings file's values but the recorder and the browser off, 60 s after 10 s from the first frame, by a probe
outside the repository (`F:\_scratch\perception_a\run.py`, not committed). deep_flow and low_flow (`device` CAMERA) with
`replay` off, their default recordings fed to the OAK4 at 50 fps (deep_flow `20261203-114356_DeepMeasurement`, its depth
beside; low_flow `20261201-210819_LowMeasure`); low_flow on PC replaying LowMeasure, no camera. The image's arrival is
the camera's video `StreamMeter` latency, item by item (capture to arrival); the pose's arrival the RAW pose latency
series; the players are the board's sets, the poses RAW's sets, the join's results what perception submits to the
perception frame join. One run each **(seen)**:

| Run                         | Image arrival mean / median / p95 ms | RAW pose latency mean / median / p95 ms | Frames | Sets with a player | Pose sets with points | Join results    | Dropped                                               |
|-----------------------------|--------------------------------------|-----------------------------------------|--------|--------------------|-----------------------|-----------------|-------------------------------------------------------|
| deep_flow, before           | 13.1 / 12.6 / 17.1                   | 23.1 / 22.2 / 31.6                      | 3000   | 2515               | 2514                  | Depth 3000      | board perception frames 4                             |
| low_flow CAMERA, before     | 12.5 / 12.6 / 14.2                   | 24.2 / 25.4 / 26.8                      | 3000   | 2580               | 2575                  | FrameMasks 3000 | none                                                  |
| low_flow PC, before         | 12.1 / 12.0 / 13.6                   | 23.9 / 23.5 / 28.2                      | 3000   | 2686               | 1344 of 1500          | Masks 2689      | SerialUploader 2, PersonSegmenter 2, PersonDetector 1 |
| deep_flow, after            | 13.6 / 13.1 / 17.0                   | 23.1 / 22.3 / 28.5                      | 3000   | 2516               | 2513                  | Depth 3000      | none                                                  |
| low_flow CAMERA, after      | 11.7 / 11.6 / 13.5                   | 19.8 / 19.3 / 25.9                      | 3000   | 2578               | 2573                  | FrameMasks 3000 | none                                                  |
| low_flow PC, after          | 12.1 / 12.0 / 13.7                   | 23.5 / 23.3 / 27.8                      | 3000   | 2686               | 1345 of 1500          | Masks 2687      | none                                                  |
| deep_flow, one answer       | 14.0 / 13.7 / 16.5                   | 21.7 / 20.7 / 27.8                      | 3000   | 2515               | 2513                  | Depth 3000      | none                                                  |
| low_flow CAMERA, one answer | 12.1 / 12.1 / 13.9                   | 24.6 / 25.9 / 27.0                      | 2999   | 2579               | 2576                  | FrameMasks 2999 | none                                                  |
| low_flow PC, one answer     | 12.2 / 12.1 / 14.1                   | 23.8 / 23.4 / 28.6                      | 3000   | 2688               | 1346 of 1500          | Masks 3000      | none                                                  |

- Before is the apps as they wired perception in `main.py`; after, with the route classes and the readout
  (LOW_FLOW.md, "The perception routes"). The players, poses and masks are as before, within 3 of 3000 **(seen)**
- On PC the poses run every other frame (`interval` 2): 1500 pose sets in 3000 frames **(seen)**
- One answer is every PC result once per image, "not run" (None) apart from "nobody" (empty), and the join without its
  asks (PERCEPTION.md, "The perception frame join"). On PC the masks are 2689 found and 311 empty in 3000 frames, every
  frame joined; the rest is as after, within 3 of 3000 **(seen)**
- low_flow CAMERA's pose latency is 4 to 6 ms lower after; the route no longer passes the camera's poses through
  `Perception`, a synchronous call, which cannot account for it, and the same setup has varied from 19 to 26 ms at the
  median between runs ("low_flow's mask from the camera: the build"), so it is not claimed **(deduction)**
- On PC the replay hands each frame on at the latency it was recorded with (`replay.Camera`), so its image arrival is
  the recording's, not a camera's; it is given for the comparison only

The readout of the after runs, sampled every 0.5 s in the window (120 samples), its median rate and latency and its
verdicts. The rates match the counts above: players and the camera's outputs about once a frame, the PC's poses at 50 / 2,
the PC's masks once a frame with the images without a player answered at their ask; every sample green, frames without
a player included (1 in 7 to 1 in 10 of LowMeasure's, 1 in 6 of DeepMeasurement's) **(seen)**:

| Run                         | Players fps / latency ms | Poses fps / latency ms | Masks fps / latency ms | Verdicts  |
|-----------------------------|--------------------------|------------------------|------------------------|-----------|
| deep_flow                   | 50.0 / 27.7              | 49.9 / 21.7            |                        | green 120 |
| low_flow CAMERA             | 49.9 / 29.9              | 49.9 / 18.7            | 49.9 / 31.8            | green 120 |
| low_flow PC                 | 50.0 / 30.5              | 25.0 / 22.8            | 50.0 / 22.7            | green 120 |
| deep_flow, one helper       | 49.9 / 29.2              | 50.0 / 24.3            |                        | green 120 |
| low_flow CAMERA, one helper | 49.9 / 28.2              | 49.9 / 20.1            | 49.9 / 29.7            | green 120 |
| low_flow PC, one helper     | 49.9 / 30.2              | 25.0 / 22.7            | 50.0 / 22.6            | green 120 |

- One helper is the readout written once (`update_readout` in `modules/camera`), after one answer per image: the PC's
  masks now count only the images RVM ran on, an empty one included, as before green **(seen)**
- The players' latency is the tracklets' arrival after the uploader straightened them, on the camera route, and the
  tracker's output at the newest capture among its players, on the PC

hd_trio with one answer, 2026-12-06: `-sim` with its settings file's values but `replay` off and the browser off,
`intro_1` (no tracklets) played through the three OAK-Ds, 60 s after 10 s from the first image, by a probe outside the
repository (`F:\_scratch\perception_a\run_hd_trio.py`), one run **(seen)**: 4132 images, 4132 perception frames;
Crops, Masks and Poses each 2756 found and 1376 empty, none not run (both models at `interval` 1); 1385 pose sets, 1382
with points; the join's readout 23 fps (the slowest camera) and 39 ms at the median; no drops in the window.
