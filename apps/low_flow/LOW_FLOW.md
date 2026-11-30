# low_flow

This document holds the comparison of low_flow's producers of poses (`pose_producer`). How the camera's poses are made
is in [INFERENCE.md](../../modules/inference/INFERENCE.md#the-cameras-poses), its chains alone in
[OAK4.md](../../modules/camera/oak4/OAK4.md#pose-chains). What is next is in [LOW_FLOW_PLAN.md](LOW_FLOW_PLAN.md).

**(deduction)** marks what is inferred; the rest is measured or in the code.

## The producers of poses compared

The camera straightens and mirrors the frame in all three ways, and `PC` and `TWO_MODELS` detect with the same model and
cut the same crop, so those two differ in the pose model and the tracker. All three ways hold 50 poses a second on one
player, with no drop in the 20 s of any run. They differ in latency and quality:

- `ONE_MODEL` has the lowest latency and keeps the player in view most. Its wrists and knees lie two to five
  times as far from the PC's as those of `TWO_MODELS`, its hips and shoulders up to twice. Its score tells nothing here: every point scores 0.5 or more.
- `TWO_MODELS` lies closest to the PC where it finds a joint. It misses the ankles, and some elbows and wrists of raised
  arms. Its pose latency is 12 to 13 ms above the PC's.
- `PC` finds nearly every joint, the ankles most of the time. Its detector loses the player in the deep bends of the
  show; its pose model then goes on in the box held, where the camera's ways go on without points.
- The three ways name a player's left and right alike. The camera's models see the mirrored frame the PC's do, so their
  joints' left and right are the models' own, as on the PC **(deduction)**.

Measured 2026-11-29, `TWO_MODELS` with Lite-HRNet as its pose model: `-sim` with `replay` off, the OAK4 fed over USB at 50 fps, the settings file's values but
`pose_crop.interval` 1, so `reprojection_placement` `DEVICE` and `pose_crop.padding` 0.25; `PC` with `DETECTOR`,
`CAMERA` with `ONE_MODEL` and with `TWO_MODELS`, one run each of 20 s from the same source frame: 301 of measure
(`20261112-125832_measure_v2`), 701 of show (`20261112-130105_show_v2`). The quality is of the source frames in all
three recordings. Latencies are from the send, median (p95) in ms; a rate is the median (lowest) of the panel's readings.

| Measure                            | `PC`        | `ONE_MODEL` | `TWO_MODELS` |
|------------------------------------|-------------|-------------|--------------|
| **measure**                        |             |             |              |
| Frames sent / back                 | 1001 / 1001 | 1004 / 1004 | 1005 / 1004  |
| `dropped_clips`                    | 0           | 0           | 0            |
| Frames with a detected box         | 995         | 1001        | 997          |
| Frames with points                 | 1001        | 1001        | 997          |
| `pose_fps`                         | 50.0 (49.5) | 50.0 (48.4) | 50.0 (47.9)  |
| `pose_min_fps`                     | 35.7 (19.4) | 39.2 (15.9) | 22.8 (17.3)  |
| `pose_drops` / `dropped_tracklets` | 0 / 0       | 0 / 0       | 0 / 0        |
| Pose latency, raw                  | 33.8 (37.3) | 29.2 (31.9) | 47.1 (51.8)  |
| Pose latency, smooth               | 36.0 (39.8) | 31.6 (34.5) | 49.7 (54.5)  |
| Box latency, recorded              | 26.9 (29.4) | 26.8 (29.2) | 46.0 (50.7)  |
| Camera CPU                         | 39 %        | 38 %        | 44 %         |
| **show**                           |             |             |              |
| Frames sent / back                 | 1005 / 1004 | 1004 / 1004 | 1005 / 1005  |
| `dropped_clips`                    | 0           | 0           | 0            |
| Frames with a detected box         | 920         | 997         | 923          |
| Frames with points                 | 957         | 976         | 898          |
| `pose_fps`                         | 50.0 (3.5)  | 50.0 (0.8)  | 49.9 (0.3)   |
| `pose_min_fps`                     | 31.7 (0.5)  | 37.2 (0.3)  | 31.8 (0.3)   |
| `pose_drops` / `dropped_tracklets` | 0 / 0       | 0 / 0       | 0 / 0        |
| Pose latency, raw                  | 33.4 (38.3) | 29.0 (31.7) | 45.0 (49.1)  |
| Pose latency, smooth               | 35.5 (40.6) | 31.4 (34.2) | 47.2 (51.7)  |
| Box latency, recorded              | 26.8 (29.3) | 26.6 (28.9) | 43.9 (48.0)  |
| Camera CPU                         | 38 %        | 33 %        | 43 %         |

The quality, matched by source frame, over the frames in which all three detect the player and have points: 988 of
measure, 894 of show. The share of points scored 0.5 or more, in %, measure / show:

| Points    | `PC`          | `ONE_MODEL`   | `TWO_MODELS`  |
|-----------|---------------|---------------|---------------|
| head      | 100.0 / 98.6  | 100.0 / 100.0 | 100.0 / 99.4  |
| shoulders | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 99.8  |
| elbows    | 100.0 / 100.0 | 100.0 / 100.0 | 91.6 / 94.7   |
| wrists    | 99.2 / 98.3   | 100.0 / 100.0 | 84.0 / 90.8   |
| hips      | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 99.0  |
| knees     | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 96.2  |
| ankles    | 95.0 / 84.1   | 100.0 / 100.0 | 0.4 / 4.5     |
| all       | 99.3 / 97.5   | 100.0 / 100.0 | 85.4 / 86.3   |

The distance between two ways' points of one joint where both score 0.5 or more, in % of the height of the PC's pose
box (its crop, 815 and 811 px at the median), median (p95), measure / show:

| Points    | `PC` to `ONE_MODEL`     | `PC` to `TWO_MODELS`    | `ONE_MODEL` to `TWO_MODELS` |
|-----------|-------------------------|-------------------------|-----------------------------|
| head      | 0.8 (1.7) / 0.8 (2.0)   | 0.9 (2.0) / 0.9 (1.7)   | 1.2 (2.2) / 1.2 (2.5)       |
| shoulders | 1.4 (2.7) / 1.7 (3.2)   | 1.0 (2.1) / 0.9 (2.1)   | 1.5 (3.5) / 2.0 (4.0)       |
| elbows    | 1.6 (7.0) / 1.8 (4.5)   | 1.0 (4.0) / 1.1 (3.1)   | 1.7 (4.4) / 2.1 (4.9)       |
| wrists    | 2.6 (5.6) / 1.8 (4.5)   | 0.8 (2.1) / 1.0 (3.2)   | 2.3 (5.2) / 1.8 (4.3)       |
| hips      | 2.0 (2.8) / 2.7 (4.7)   | 1.8 (3.4) / 1.5 (3.9)   | 3.6 (5.1) / 3.9 (6.6)       |
| knees     | 3.1 (6.1) / 2.3 (4.0)   | 0.6 (1.3) / 0.9 (2.0)   | 3.2 (6.3) / 2.5 (4.4)       |
| ankles    | 5.2 (7.6) / 4.0 (5.7)   | 0.9 (1.6) / 2.3 (3.6)   | 3.4 (6.0) / 5.3 (6.5)       |
| all       | 1.6 (6.2) / 1.7 (4.5)   | 1.0 (2.6) / 1.0 (2.5)   | 1.8 (4.9) / 1.8 (5.0)       |

The ankles of `TWO_MODELS` are 7 points of measure and 80 of show.

The tracklets' boxes of `TWO_MODELS` against the PC way's, by source frame, the largest of a box's four edges:

| Recording | Frames with both | Apart, median (p95) | Overlap (IoU), median |
|-----------|------------------|---------------------|-----------------------|
| measure   | 991              | 3.7 (23.5) px       | 0.982                 |
| show      | 919              | 2.9 (9.4) px        | 0.985                 |

Fed the very same frames in order, the two chains' detections and tracklets are identical: 720 of 720 of measure,
by the probe at 60 fps, and so are two runs of one chain. Two runs of the app start the tilt correction on
another reading, 0.01° apart at most in measure, so their straight frames lie a few hundredths of a pixel apart, and the
detector's quantized boxes a step (2.9 px) or more **(deduction)**.

What limits these numbers:

- A distance is between two models; none of them is the truth. A score is each model's own, so 0.5 is not the same
  certainty in each **(deduction)**. The distances leave out what a way misses, the hard joints **(deduction)**.
- The show's lowest rates are its content's: up to about frame 700 the player stands at the frame's edge, where the
  tracker adds no player, and from about frame 1575 to 1614 they bend down and the boxes are lost.
- A fed way sees H.264 video where the live camera's models see its raw frame, and a fed camera runs no sensor, so its
  load is below live's **(deduction)**. A fed frame is stamped at its send, a live one at its capture, so latencies
  compare among the fed ways only. All hold the color warp's 15 ms ([OAK4.md](../../modules/camera/oak4/OAK4.md#the-color-warp)).
- `TWO_MODELS` and the PC crop the box times 1.25, the camera at the detection, the PC at its tracker's predicted box;
  `ONE_MODEL` sees 512x288, `DETECTOR` and `TWO_MODELS`' detector 640x512.
- The PC's rate includes the segmentation's load on the same GPU. In `CAMERA` the pose crop is still cut on the GPU,
  with nobody reading it.
- `TWO_MODELS` joins its boxes to their keypoints in `KeypointJoin`, up to 8 frames, 160 ms at 50 fps **(deduction)**.
  A frame whose keypoints still come when a later frame has no detection loses them
  ([OAK4.md](../../modules/camera/oak4/OAK4.md#pose-chains)).
