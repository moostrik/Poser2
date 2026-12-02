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

Built: RVM takes the crop at the cameras' rows by 3:4 and its refiner gives the matte at it (PERCEPTION.md, the
numbers in TIMING.md, "The mask at the crop's size"). Two questions are Matthias's:

- The dynamic engine or a fixed one per crop size: the two measured as fast in low_flow, alone and in the app. The
  fixed 600x800 engine is kept on disk for the choice (`apps/low_flow/data/models/rvm_mobilenetv3_640x480_fp16_600x800.trt`,
  built by hand, in no `makemodels.bat` line).
- Whether the refiner's edges hold at ratio 0.8, as it was trained at 0.25 **(deduction)**: by eye in low_flow, the
  view's mask.

## C. The mask's memory per player

RVM carries each player's memory from frame to frame and needs about 15 frames to settle after it starts from zero
(RVM's paper, not checked here).

C1. **The reset as a switch.** Today `reset_interval` wipes every player's memory each 60 batches in low_flow (1.2 s)
    and 240 in hd_trio, and cannot be turned off (`min=1`) **(seen)**; it was put in against artifacts (Matthias). A
    `reset_enabled` switch beside the interval, off in both apps' settings files, so the artifacts can be judged with
    the memory kept, and the reset turned back on if they return.
C2. **The memory follows the player, not the id.** Today the memory is keyed by `track_id` alone and rebuilt each batch
    from the batch's players (`Segmenter._infer`) **(seen)**: a player whose image dropped for one frame starts again
    from zero, and a new player who takes an id with no batch between inherits the last player's memory. The crop
    hands on its tracklet's birth (`created_at`, as `Perception` keeps its filters); the segmenter keeps each player's
    birth with the memory, starts from zero when the birth differs, keeps a player's memory through a dropped image,
    and lets go of ids no longer among the poses. Unit tests: a new birth starts from zero, a dropped image keeps it.
C3. **The check.** low_flow `-sim` on `20261201-210819_LowMeasure`, reset off: a mask on every frame with a player and the
    `Segmentation` timer as at B3; the artifacts seen in the app (his eye).

## D. RVM on the OAK4

low_flow's mask runs on the PC's GPU beside the fluid, about 5 ms in the app against 2.3 alone **(seen, B3)**; on the
camera it would come with the frame, as the camera route's poses do. No one has published RVM on RVC4 **(seen,
research report)**, so a probe answers whether it fits: outside the repository, nothing in low_flow changes.

D1. **The model on the NPU.** B1's graph at a fixed 600x800 crop (480x640 network, refiner, inputs `src` and
    `r1i`..`r4i`, outputs `pha` and `r1o`..`r4o`), compiled for RVC4 with the local modelconverter, FP16 where RVC4 takes
    it, else w8a16 calibrated on LowMeasure crops. Timed alone on the NPU, its memory fed back each frame, and its masks
    against the PC engine's on the same 200 LowMeasure crops (mean and p99.9 difference).
D2. **Beside the pose chain.** LowMeasure fed through the camera chain at interval 1 (YOLO, tracker, RTMPose-l) with RVM
    on the pose's crop box, its memory looped on the device (Script node): the chain's pose and mask arrival, drops and
    the camera's CPU against the chain alone.

The numbers go into TIMING.md; whether low_flow takes the mask from the camera is planned then.

## Owed

- low_flow's camera route live on the OAK4, with a player.
- deep_flow's replay: its poses' way is new, and the plan's runs had none of it.
