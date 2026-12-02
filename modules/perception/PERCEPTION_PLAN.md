# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## H. A faster people finder on the camera

YOLOv8n on the camera is fast, its boxes about 13 ms before YOLO26n-seg's, but finds and keeps the players worse than
YOLO26n: more tracks and re-ids on `3_person_long` (TIMING.md, "The tracker's ids with YOLO26n's boxes") **(seen)**.
YOLO26n without its mask head may give YOLO26n's boxes near YOLOv8n's speed **(deduction)**. The topic stops after the
probe, for Matthias to judge.

1. **The probe**, outside the repository: YOLO26n detection (COCO, person) exported as the seg model was, compiled at
   640x512 in w8a16 and FP16, the suppression on the camera (`nms.py`), against YOLOv8n and YOLO26n-seg: alone on the
   NPU (network, parser, round trip, player found), in `TWO_MODELS` fed LowMeasure (box and pose arrival, drops,
   camera CPU), and through the device tracker on `3_person_long` (tracks, re-ids, double tracks, players without a
   box); the numbers into TIMING.md.

## Owed

- low_flow's camera route live on the OAK4, with a player.
- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `pose_producer` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- deep_flow's replay: its poses' way is new, and the plan's runs had none of it.
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

Rules it touches: none (a probe outside the repository; TIMING.md follows `.claude/rules/docs.md`).
