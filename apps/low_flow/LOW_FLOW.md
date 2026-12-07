# low_flow

This document holds low_flow's camera pipeline and the comparison of where low_flow's perception runs (`device`). What
each runs on the camera and on the PC, and how the camera's poses are made, is in
[PERCEPTION.md](../../modules/perception/PERCEPTION.md#the-cameras-poses), the camera's stages in
[OAK4.md](../../modules/camera/oak4/OAK4.md#pose-stages). What is next is in [LOW_FLOW_PLAN.md](LOW_FLOW_PLAN.md).

**(deduction)** marks what is inferred; the rest is measured or in the code.

## The camera pipeline

At `device` `CAMERA` each OAK4 runs `LowFlowCameraPipeline` ([camera_pipeline.py](camera_pipeline.py)), written out
from the camera's stages ([OAK4.md](../../modules/camera/oak4/OAK4.md#the-backend)): YOLO26n-seg on the straightened
copy, the suppression and the tracker; the pose crop of up to `max_players` players, RTMPose-l on each and the gather;
and each frame's player masks. It runs by `perception.camera`'s `person_detector` and `pose_crop` groups, with the archives
from the repository's `data/models`. `CameraPerception` makes each camera's pipeline, which the camera takes at its
construction, so `main.py` makes the perception route before the cameras and gives it the cameras after. The tracklets go out through the camera; the poses and the masks through the pipeline's
`add_poses_callback` and `add_masks_callback`, the masks recorded as the pipeline hands them; a replay's poses and masks come from a `TrackReplay` each, which `main.py` wires to
`CameraPerception.submit_poses` and `submit_masks`. At `PC` the camera runs no
pipeline and hands on its frames only.

## The perception routes

`main.py` reads `device` once and builds one class: `CameraPerception` ([camera_perception.py](camera_perception.py))
takes the camera's results onto the PC, `PcPerception` ([pc_perception.py](pc_perception.py)) runs the whole chain on the
PC. Both are a `PerceptionRoute` ([perception_route.py](perception_route.py)): the players, the pose sets (the pose
pipeline's frame source), the aspect of the box their points are counted in (`aspect_ratio`: the pose model's card on
the PC, the pose archive's input size on the camera) and the results the perception frame join waits for, `FrameMasks` on the camera, RVM's `Masks` on the PC, one for every image ([PERCEPTION.md](../../modules/perception/PERCEPTION.md#the-perception-frame-join)). The two share no code; `main.py` wires the join, the
pose pipeline, the board and the recorder to the one it built. On `PC` it is the detector, OC-SORT, the player selector, the
crop step, the pose model and RVM; on `CAMERA` the camera pipeline's players, poses and masks, and no player selector on the PC.
Each pipeline has its own settings class, a group in `perception`: `camera` (`CameraPerceptionSettings`) before `pc`
(`PcPerceptionSettings`), and the pipeline not chosen is greyed as a whole. The camera is given no group of the PC's.

| `device` | Live or fed ([OAK4.md](../../modules/camera/oak4/OAK4.md#fed-a-recording)) | -sim on `replay.Camera`                                 |
|----------|----------------------------------------------------------------------------|---------------------------------------------------------|
| `PC`     | no camera pipeline, the PC detector and the PC's model, RVM                | the same on the replayed video                          |
| `CAMERA` | `LowFlowCameraPipeline`, the camera's players, poses and masks             | the recorded players, poses and masks as the camera's   |

On `CAMERA`, `CameraPerception` reads out what it takes onto the PC in its own group, a `StreamSettings` group each
(`players`, `poses`, `masks`): one `StreamMeter` per camera, the worst camera's shown, updated on the render tick
(`update_readout` in [stream_meter.py](../../modules/camera/stream_meter.py)), judged against `input_fps`; it counts
every frame its output answered, an empty answer included, so an empty room is green. On `PC` each model reads out its
own stream in its own group, against `input_fps` over its `interval`
([PERCEPTION.md](../../modules/perception/PERCEPTION.md#perceptions-health)).

## The producers of poses compared

Both ways run on the same values (the detector's thresholds, the player selector's, the crop's padding, the pose model), so
they compare. The measurements below are of a pipeline since changed: the frame straightened on the camera in both ways
and sent so to the PC, the camera's detector in both, the box predicted on the PC, a lost player posed only on the PC, the camera's points in
the PC's crops, and Lite-HRNet on the camera.

The camera straightened and mirrored the frame in both ways, and `PC` and the pose stages detect with the same model and
cut the same crop, so they differ in the pose model and the player selector. Both ways hold 50 poses a second on one
player, with no drop in the 20 s of any run. They differ in latency and quality:

- The pose stages lie close to the PC where it finds a joint. It misses the ankles, and some elbows and wrists of raised
  arms. Its pose latency is 12 to 13 ms above the PC's.
- `PC` finds nearly every joint, the ankles most of the time. Its detector loses the player in the deep bends of the
  show; its pose model then goes on in the box held, where the camera's way goes on without points.
- Both ways name a player's left and right alike. The camera's models see the mirrored frame the PC's do, so their
  joints' left and right are the models' own, as on the PC **(deduction)**.

Measured 2026-11-29, the pose stages with Lite-HRNet as its pose model: `-sim` with `replay` off, the OAK4 fed over USB at 50 fps, the settings file's values but
the PC's pose on every frame, the camera's models on their straightened copy, and `camera.pose_crop.padding` 0.25; `PC` with `PERSONS`,
`CAMERA` with the pose stages, one run each of 20 s from the same source frame: 301 of measure
(`20261112-125832_measure_v2`), 701 of show (`20261112-130105_show_v2`). The quality is of the source frames in both
recordings. Latencies are from the send, median (p95) in ms; a rate is the median (lowest) of the panel's readings.

| Measure                            | `PC`        | pose stages   |
|------------------------------------|-------------|---------------|
| **measure**                        |             |               |
| Frames sent / back                 | 1001 / 1001 | 1005 / 1004   |
| `dropped_clips`                    | 0           | 0             |
| Frames with a detected box         | 995         | 997           |
| Frames with points                 | 1001        | 997           |
| `pose_fps`                         | 50.0 (49.5) | 50.0 (47.9)   |
| `pose_min_fps`                     | 35.7 (19.4) | 22.8 (17.3)   |
| `pose_drops` / `dropped_tracklets` | 0 / 0       | 0 / 0         |
| Pose latency, raw                  | 33.8 (37.3) | 47.1 (51.8)   |
| Pose latency, smooth               | 36.0 (39.8) | 49.7 (54.5)   |
| Box latency, recorded              | 26.9 (29.4) | 46.0 (50.7)   |
| Camera CPU                         | 39 %        | 44 %          |
| **show**                           |             |               |
| Frames sent / back                 | 1005 / 1004 | 1005 / 1005   |
| `dropped_clips`                    | 0           | 0             |
| Frames with a detected box         | 920         | 923           |
| Frames with points                 | 957         | 898           |
| `pose_fps`                         | 50.0 (3.5)  | 49.9 (0.3)    |
| `pose_min_fps`                     | 31.7 (0.5)  | 31.8 (0.3)    |
| `pose_drops` / `dropped_tracklets` | 0 / 0       | 0 / 0         |
| Pose latency, raw                  | 33.4 (38.3) | 45.0 (49.1)   |
| Pose latency, smooth               | 35.5 (40.6) | 47.2 (51.7)   |
| Box latency, recorded              | 26.8 (29.3) | 43.9 (48.0)   |
| Camera CPU                         | 38 %        | 43 %          |

The quality, matched by source frame, over the frames in which both, and a third way since removed, detect the player
and have points: 988 of measure, 894 of show. The share of points scored 0.5 or more, in %, measure / show:

| Points    | `PC`          | pose stages   |
|-----------|---------------|---------------|
| head      | 100.0 / 98.6  | 100.0 / 99.4  |
| shoulders | 100.0 / 100.0 | 100.0 / 99.8  |
| elbows    | 100.0 / 100.0 | 91.6 / 94.7   |
| wrists    | 99.2 / 98.3   | 84.0 / 90.8   |
| hips      | 100.0 / 100.0 | 100.0 / 99.0  |
| knees     | 100.0 / 100.0 | 100.0 / 96.2  |
| ankles    | 95.0 / 84.1   | 0.4 / 4.5     |
| all       | 99.3 / 97.5   | 85.4 / 86.3   |

The distance between the two ways' points of one joint where both score 0.5 or more, in % of the height of the PC's pose
box (its crop, 815 and 811 px at the median), median (p95), measure / show:

| Points    | `PC` to pose stages   |
|-----------|-----------------------|
| head      | 0.9 (2.0) / 0.9 (1.7) |
| shoulders | 1.0 (2.1) / 0.9 (2.1) |
| elbows    | 1.0 (4.0) / 1.1 (3.1) |
| wrists    | 0.8 (2.1) / 1.0 (3.2) |
| hips      | 1.8 (3.4) / 1.5 (3.9) |
| knees     | 0.6 (1.3) / 0.9 (2.0) |
| ankles    | 0.9 (1.6) / 2.3 (3.6) |
| all       | 1.0 (2.6) / 1.0 (2.5) |

The ankles of the pose stages are 7 points of measure and 80 of show.

The tracklets' boxes of the pose stages against the PC way's, by source frame, the largest of a box's four edges:

| Recording | Frames with both | Apart, median (p95) | Overlap (IoU), median |
|-----------|------------------|---------------------|-----------------------|
| measure   | 991              | 3.7 (23.5) px       | 0.982                 |
| show      | 919              | 2.9 (9.4) px        | 0.985                 |

Fed the very same frames in order, the detections and tracklets of two runs are identical: 720 of 720 of measure,
by the probe at 60 fps. Two runs of the app start the tilt correction on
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
- The pose stages and the PC crop the box times 1.25, the camera at the detection, the PC at its tracker's predicted box;
  `PERSONS` and the pose stages' detector see 640x512.
- The PC's rate includes the segmentation's load on the same GPU. In `CAMERA` these runs hold a pose crop cut on the GPU as well, with
  nobody reading it.
- The pose stages held a frame's boxes until its keypoints came, up to 8 frames, 160 ms at 50 fps **(deduction)**, and a
  frame whose keypoints came after a later frame's lost them; the poses are a message of their own since
  ([OAK4.md](../../modules/camera/oak4/OAK4.md#pose-stages)).
