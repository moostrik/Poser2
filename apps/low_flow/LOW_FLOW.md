# low_flow

This document holds the comparison of low_flow's producers of poses (`pose_producer`). How the camera's poses are made
is in [INFERENCE.md](../../modules/inference/INFERENCE.md#the-cameras-poses), its chains alone in
[OAK4.md](../../modules/camera/oak4/OAK4.md#pose-chains). What is next is in [LOW_FLOW_PLAN.md](LOW_FLOW_PLAN.md).

**(deduction)** marks what is inferred; the rest is measured or in the code.

## The producers of poses compared

All three ways hold 50 poses a second on one player, with no drop in the 20 s of any run. They differ in latency and
quality:

- `ONE_MODEL` has the lowest latency and loses the player least. Its shoulders, wrists and knees lie about twice as far
  from the PC's as those of `TWO_MODELS`. Its score tells nothing here: every point scores 0.5 or more, the ankles
  too, which are below the frame in the pictures looked at.
- `TWO_MODELS` lies closest to the PC where it finds a joint, and misses the most: the elbows and wrists of raised arms,
  and the ankles. Its pose latency is 9 to 12 ms above the PC's.
- `PC` finds nearly every joint. Its detector loses the player most, in the deep bends of the show; its pose model then
  goes on in the box held, where the camera's ways go on without points.
- The three ways name a player's left and right alike. The camera's models see the frame before its mirror;
  `mirror_keypoints` mirrors their points and swaps each left and right pair. In all 989 frames of measure, the shoulders
  of `ONE_MODEL` fit the PC's better as labelled than swapped; for show and `TWO_MODELS` the same is a **(deduction)**,
  from the one function their points all pass.

Measured 2026-11-29: `-sim` with `replay` off, the OAK4 fed over USB at 50 fps, the settings file's values but
`pose_crop.interval` 1; `PC` with `DETECTOR`, `CAMERA` with `ONE_MODEL` and with `TWO_MODELS`, one run each of 20 s on
the same source frames, every one of which is in each recording: 301 to 1304 of measure
(`20261112-125832_measure_v2`), 701 to 1704 of show (`20261112-130105_show_v2`). Latencies are from the send, median
(p95) in ms; a rate is the median (lowest) of the panel's readings.

| Measure                            | `PC`        | `ONE_MODEL` | `TWO_MODELS` |
|------------------------------------|-------------|-------------|--------------|
| **measure**                        |             |             |              |
| Frames sent / back                 | 1004 / 1004 | 1004 / 1004 | 1004 / 1004  |
| `dropped_clips`                    | 0           | 0           | 0            |
| Frames with a detected box         | 991         | 1004        | 1002         |
| Frames with points                 | 1004        | 1004        | 1002         |
| `pose_fps`                         | 50.0 (49.8) | 50.0 (49.7) | 50.0 (48.9)  |
| `pose_min_fps`                     | 36.0 (17.7) | 37.7 (16.0) | 38.5 (16.6)  |
| `pose_drops` / `dropped_tracklets` | 0 / 0       | 0 / 0       | 0 / 0        |
| Pose latency, raw                  | 17.5 (20.6) | 13.1 (15.0) | 29.2 (31.6)  |
| Pose latency, smooth               | 19.9 (23.1) | 15.5 (17.5) | 31.8 (34.4)  |
| Box latency, recorded              | 10.7 (11.8) | 10.6 (11.4) | 28.0 (30.1)  |
| **show**                           |             |             |              |
| Frames sent / back                 | 1004 / 1004 | 1004 / 1004 | 1005 / 1004  |
| `dropped_clips`                    | 0           | 0           | 0            |
| Frames with a detected box         | 927         | 981         | 972          |
| Frames with points                 | 959         | 973         | 958          |
| `pose_fps`                         | 49.9 (1.5)  | 50.0 (0.3)  | 50.0 (0.5)   |
| `pose_min_fps`                     | 33.8 (0.5)  | 38.2 (0.3)  | 35.5 (0.3)   |
| `pose_drops` / `dropped_tracklets` | 0 / 0       | 0 / 0       | 0 / 0        |
| Pose latency, raw                  | 17.7 (20.9) | 13.0 (14.6) | 26.4 (30.7)  |
| Pose latency, smooth               | 20.3 (23.4) | 15.4 (17.2) | 28.8 (33.5)  |
| Box latency, recorded              | 11.0 (11.9) | 10.5 (11.3) | 25.5 (29.4)  |

The quality, matched by source frame, over the frames in which all three detect the player and have points: 989 of
measure, 899 of show. The share of points scored 0.5 or more, in %, measure / show:

| Points    | `PC`          | `ONE_MODEL`   | `TWO_MODELS` |
|-----------|---------------|---------------|--------------|
| head      | 100.0 / 98.2  | 100.0 / 100.0 | 99.9 / 98.6  |
| shoulders | 100.0 / 100.0 | 100.0 / 100.0 | 99.8 / 99.7  |
| elbows    | 100.0 / 100.0 | 100.0 / 100.0 | 86.6 / 91.4  |
| wrists    | 97.9 / 98.2   | 100.0 / 100.0 | 76.6 / 84.6  |
| hips      | 100.0 / 100.0 | 100.0 / 100.0 | 99.8 / 97.6  |
| knees     | 100.0 / 100.0 | 100.0 / 100.0 | 99.8 / 81.8  |
| ankles    | 55.0 / 52.7   | 100.0 / 100.0 | 0.0 / 0.0    |
| all       | 94.5 / 93.7   | 100.0 / 100.0 | 83.8 / 82.5  |

The distance between two ways' points of one joint where both score 0.5 or more, in % of the height of the PC's pose
box (its crop, 731 and 726 px at the median), median (p95), measure / show:

| Points    | `PC` to `ONE_MODEL`     | `PC` to `TWO_MODELS`    | `ONE_MODEL` to `TWO_MODELS` |
|-----------|-------------------------|-------------------------|-----------------------------|
| head      | 0.8 (1.7) / 0.9 (2.0)   | 1.0 (2.0) / 0.8 (1.7)   | 1.0 (2.4) / 1.1 (2.4)       |
| shoulders | 1.8 (4.7) / 2.2 (4.3)   | 1.0 (2.3) / 0.9 (2.2)   | 2.1 (4.5) / 2.6 (4.8)       |
| elbows    | 1.6 (4.4) / 2.0 (5.0)   | 1.1 (5.1) / 1.5 (3.6)   | 1.9 (4.8) / 2.8 (6.0)       |
| wrists    | 1.5 (4.4) / 1.7 (4.6)   | 0.8 (2.3) / 0.9 (2.5)   | 1.7 (4.3) / 2.0 (4.5)       |
| hips      | 1.3 (3.9) / 2.8 (5.2)   | 2.0 (3.8) / 1.8 (3.5)   | 3.5 (5.6) / 4.4 (7.1)       |
| knees     | 2.2 (3.4) / 2.3 (4.5)   | 1.3 (3.7) / 1.3 (2.5)   | 2.9 (6.2) / 3.0 (5.8)       |
| ankles    | 1.7 (3.9) / 1.8 (4.8)   | none                    | none                        |
| all       | 1.3 (3.7) / 1.7 (4.4)   | 1.1 (3.3) / 1.1 (2.7)   | 1.8 (5.2) / 2.0 (5.7)       |

What limits these numbers:

- A distance is between two models; none of them is the truth. A score is each model's own, so 0.5 is not the same
  certainty in each **(deduction)**. The distances leave out what a way misses, the hard joints **(deduction)**.
- The show's lowest rates are its content's: up to about frame 700 the player stands at the frame's edge, where the
  tracker adds no player, and from about frame 1575 to 1614 they bend down and the boxes are lost.
- A fed way sees H.264 video where the live camera's models see its raw frame, and a fed camera runs no sensor, so its
  load is below live's **(deduction)**. A fed frame is stamped at its send, a live one at its capture, so latencies
  compare among the fed ways only.
- The numbers were measured with the PC's `pose_crop.padding` at 0.1, where the settings file has 0.25.
- `TWO_MODELS` crops with padding 0.0, the PC with 0.1; `ONE_MODEL` sees 512x288, `DETECTOR` 640x512.
- The PC's rate includes the segmentation's load on the same GPU. In `CAMERA` the pose crop is still cut on the GPU,
  with nobody reading it.
- `TWO_MODELS` joins its boxes to their keypoints in `KeypointJoin`, up to 8 frames, 160 ms at 50 fps **(deduction)**.
