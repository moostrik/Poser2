# low_flow

This document holds low_flow's camera pipeline and where low_flow's perception runs (`device`). What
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
