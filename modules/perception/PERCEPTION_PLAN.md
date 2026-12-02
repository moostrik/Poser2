# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## E. Boxes and masks from one model on the OAK4

The goal is all perception on the camera, so low_flow can run on an older PC (GeForce 1660 Super) that holds the 2D
fluid but likely not RVM (Matthias, 2026-12-02; **(deduction)** for the 1660). RVM on the OAK4 takes 61 ms a frame
**(seen, TIMING.md)**. The camera's detector today is YOLOv8n at 640x512 (`PERSON_DETECTOR_ARCHIVE`, compiled through
HubAI), whose boxes go from its `DetectionNetwork` to the device's `ObjectTracker` (`add_detector`, `add_tracker` in
[pipeline.py](../camera/oak4/pipeline.py)). An instance-segmentation model in its place gives each player's box and mask
from one network, so the mask costs little beside the detector **(deduction)**. A basic mask is better than none
(Matthias).

1. **The probe**, outside the repository (`F:\_scratch\seg_oak4\`): YOLO26-seg, nano and small, compiled for RVC4 with
   the local modelconverter at 640x512, FP16 and w8a16; RTMDet-Ins tiny as the Apache-licensed alternative. Each alone
   on the NPU, then in place of YOLOv8n in `TWO_MODELS` at interval 1 (the tracker, RTMPose-l) on
   `20261201-210819_LowMeasure` fed at 50 fps: pose arrival, mask arrival, drops, camera CPU, against today's chain
   (TIMING.md's seen numbers where they exist). The masks against the PC's RVM on the same frames: IoU and the edge
   band; the person boxes against YOLOv8n's.
2. **The mask's edge on the PC.** The mask comes up once, at the model's mask size; a guided filter on the PC's GPU,
   the full picture as its guide, brings it to the crop's size. Checked in the same runs against RVM; its GPU time on
   the 4090 (the 1660 is not here).

The numbers go into TIMING.md. Whether the camera's detector and low_flow's mask change is planned then.

## Owed

- low_flow's camera route live on the OAK4, with a player.
- deep_flow's replay: its poses' way is new, and the plan's runs had none of it.
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).
