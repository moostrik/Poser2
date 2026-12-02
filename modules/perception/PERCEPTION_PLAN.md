# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## E. Boxes and masks from one model on the OAK4

The goal is all perception on the camera, so low_flow can run on an older PC (GeForce 1660 Super) that holds the 2D
fluid but likely not RVM (Matthias, 2026-12-02; **(deduction)** for the 1660). RVM on the OAK4 takes 61 ms a frame
**(seen, TIMING.md)**. The camera's detector today is YOLOv8n at 640x512 (`PERSON_DETECTOR_ARCHIVE`, compiled through
HubAI), whose boxes go from its `DetectionNetwork` to the device's `ObjectTracker` (`add_detector`, `add_tracker` in
[pipeline.py](../camera/oak4/pipeline.py)). A basic mask is better than none (Matthias).

Probed (TIMING.md, "Boxes and masks on the OAK4"): YOLO26n-seg FP16 in YOLOv8n's place decodes on the device's own
parser, its boxes into the tracker and every frame's mask (640x512) to the PC 12 ms after today's boxes, the poses at
most 4 ms later, no drops but one burst in ten runs, the camera's CPU from 22 to 30 %; its mask against RVM's IoU 0.89,
0.91 after the guided filter, which takes 0.12 ms on the 4090. YOLO26s adds 4 ms and no closer mask. RTMDet-Ins tiny
is the closest to RVM (IoU 0.92) but its decode does not run on the device's parser. The question, Matthias's: whether
the camera's detector becomes YOLO26n-seg and low_flow takes its mask through the guided filter in place of RVM.

## Owed

- low_flow's camera route live on the OAK4, with a player.
- deep_flow's replay: its poses' way is new, and the plan's runs had none of it.
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).
