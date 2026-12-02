# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## A. low_flow's 1% low

**Parked** (Matthias, 2026-12-01). The probe waits, not yet run, at `F:\_scratch\low_flow_gaps\gaps_probe.py`.
The bursts in today's logs (5 to 19 drops within about 1 s) were all in -sim replays; none has run live yet.

low_flow's perception frames (the picture with its mask) average a full 50 fps, but their 1% low is about 30: one gap
in a hundred is 27 to 31 ms instead of 20. The poses alone, which never wait for a mask, already sit at 37 to 38; the
mask takes off another 2 to 8. The old code gives the same **(seen, seven replays, 2026-12-01)**. Where the late gaps
come from is not known. Each step runs low_flow `-sim` on `20261201-210819_LowMeasure`, 40 s after 15 s of play, at
least two runs of each setup, as drops come in bursts in some runs and not in others of the same code **(seen)**.

1. **Where the late gaps enter.** Today only the chain's end is measured, so a late gap can't be put on a stage. A probe
   (not committed) stamps each frame on `perf_counter` at every hand-on: the replay camera's frame, the upload
   finished, the crops cut, the mask's start and end, the join's frame, and the render's tick. For each point it gives
   the average, the 1% low, and for each late gap at the end the stage where the time was added. The same with the
   fluid off, to see whether the render's GPU work is what delays the chain. The replay's own 1% low says whether the
   replay adds gaps that a live camera would not.
2. **What the mask model adds.** Alone it takes 2.75 / 4.38 ms (mean / p99) at `EXTREME` (768x1024), in the app 7.96 / 12.73
   **(seen, TIMING.md)**: the rest is waiting for the GPU **(deduction)**. Its `Segmentation` timer's spread in the
   step 1 runs, then the same runs at `ULTRA` (384x512, 1.64 / 2.79 ms alone), show what a smaller input does to the 1% low.

The numbers go into TIMING.md. The fix follows from what steps 1 and 2 show and is planned then.

## B. The mask at the source's own size

The mask's crop is cut at `EXTREME` (768x1024) while low_flow's picture has 800 rows and hd_trio's studio 720, so even
the largest player is upscaled; the network runs at that size, twice the largest RVM gives for full-body shots (480x640
for a 3:4 crop, from its README's table, not checked here), and the exported models hold no refiner **(seen: settings,
camera modes, the ONNX files)**. RVM's way to a large mask is a smaller network with its refiner, which brings the mask
back to the crop's size guided by the full picture. One model takes any crop size, as the sources differ and may grow
(Matthias, 2026-12-01). The crop size is the largest a player's crop can be: each crop is still its box and padding
resampled to it (`CropExtractor._cut`) **(seen)**.

B1. **The export.** Today `tools/models/export_rvm_to_onnx.py` exports at ratio 1, where RVM skips its refiner, and the
    segmenter resizes crops to the model's size itself (`needs_resize` in `Segmenter._infer`) and sizes its zero states
    by the crop (`_setup`) **(seen)**. It becomes: the graph resizes the crop to the network's size (480x640, the
    script's default argument; a smaller one is one export away, no app setting), runs the network and the refiner, and
    gives `pha` at the crop's size, without `fgr`, which the segmenter doesn't read **(seen)**; the crop's height and
    width are dynamic, the network's and the recurrent states' fixed. The segmenter's own resize goes and its zero
    states take the network's size. The engine (`export_rvm_onnx_to_trt.py`, `makemodels.bat`) gets one optimization
    profile from 384x512 to 1080x1440, its optimum at low_flow's 600x800; for B3 only, a fixed 600x800 engine of the same
    graph. Checked against RVM's PyTorch on crops of `20261201-210819_LowMeasure`: the same mask within FP16, the
    refiner on its own too, as its variances are differences of near numbers where FP16 is weakest **(deduction)**; if it
    is off, the refiner stays FP32.
B2. **The settings.** Today the segmentation's size is a fixed list (`Resolution`, `RESOLUTION_DIMS`, `_MODELS`) whose
    largest upscales, and one number is both the crop's and the network's. The crop's size becomes the camera's
    delivered rows by 3:4 (low_flow: oak4 `delivered_size` from its camera settings, 600x800; hd_trio: its OAK-D mode's
    rows, 540x720 in the studio, 810x1080 at umu), which `low_flow/main.py` and `hd_trio/main.py` pass to `CropExtractor`
    in place of `segmentation.width/height`; one size for every player, so a frame's crops stay one batch. The list, its
    ONNX files, engines and `makemodels.bat` lines go, with the `resolution` key in both apps' settings files, the model
    name test in `test_segmenter.py`, and PERCEPTION.md's model file name and segmentation section (clean break).
    hd_trio's crop, which its board also reads, changes size with it.
B3. **The check.** Whether the dynamic engine is slower than a fixed one, and whether the refiner's mask is better than
    the plain network's, is not known. low_flow `-sim` on `20261201-210819_LowMeasure`: the dynamic engine, the fixed
    600x800 engine and `ULTRA` (384x512, no refiner; its run made before B2 removes it), the `Segmentation` timer's mean /
    p99 in the app and each engine alone (`scripts/model_benchmark.py`), and the mask's edges seen in the app (his eye).
    The dynamic engine stays unless it is much slower than the fixed one, his call on the numbers (2026-12-01). The
    refiner was trained at ratio 0.25, so its edges at 0.8 are the open point **(deduction)**. hd_trio `-sim` on
    `intro_1`, 3 players at its new crop size: masks on every player, no drops. The numbers go into TIMING.md.

## Owed

- low_flow's camera route live on the OAK4, with a player.
- deep_flow's replay: its poses' way is new, and the plan's runs had none of it.
