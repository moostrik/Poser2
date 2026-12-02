# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## H. YOLO26n as the camera's people finder

YOLOv8n on the camera finds and keeps the players worse than YOLO26n: on `3_person_long` 32 tracks and 20 re-ids
against 18 and 7, and about 230 frames with a player only YOLO26n finds against about 45 the other way
**(seen, TIMING.md, "A faster people finder on the camera: the probe")**. YOLO26n's boxes come later (27 ms against
16 to 25) but its poses do not (about 21 ms both), and the poses are what the apps wait for **(seen)**. The switch:
Matthias, 2026-12-02.

H1. **The camera's chains find players with YOLO26n.** `DetectorModel.YOLO26N` (w8a16, the probe's export with the
   one-to-one head, compiled in the local modelconverter) replaces `YOLOV8N` in both OAK4 chains. The suppression on
   the camera (`nms.py`) runs before the tracker in both: `add_detector_chain` has none today, so YOLO26n there would
   start two tracks on one player **(seen, the probe)**. `require_detector` takes YOLO26N in both chains and YOLO26N_SEG
   in the pose chain only; low_flow's camera route keeps YOLO26N_SEG. YOLOv8n's OAK4 archive and enum member go.
H2. **The PC's person finder is YOLO26n in the OAK4 apps.** The PC tracker mimics the camera's and both pipelines share
   one set of settings, so deep_flow and low_flow find players with the camera's model (Matthias, 2026-12-02). hd_trio
   and white_space keep YOLOv8n at 512x448, the model their OAK-D cameras run, until hd_trio moves to the PC pipeline
   (Matthias, 2026-12-02). The PC model is exported from the same weights with the same one-to-one head as the
   camera's. `person/decode.py` reads YOLOv8's layout today **(seen)**; it reads each model's by its name, its
   suppression kept. `Resolution.model` (`person/resolution.py`) names `yolov8n_coco_512x448` for the OAK-D size and
   `yolo26n_coco_<size>` for the three OAK4 sizes; `makemodels.bat` builds low_flow's three engines from YOLO26n and
   keeps the two 512x448 lines. The tests' YOLOv8 stubs (`test_decode`, `test_person_detector`) get a YOLO26 case;
   PERCEPTION.md and OAK4.md follow.
H3. **The check.** deep_flow's chain fed `DeepMeasurement` with the depth beside it, as deep_flow runs: YOLO26n's
   network takes about 4 ms more of the NPU than YOLOv8n's **(seen, TIMING.md)**, and the neural depth runs on the same
   NPU, so depth and pose arrival may move **(deduction)**: depth arrival, pose arrival, drops, camera CPU and tracks
   against today's chain with depth. low_flow `-sim` once by the PC route. The numbers into TIMING.md.

## Owed

- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `pose_producer` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

Rules it touches: CLAUDE.md API evolution (YOLOv8n leaves the OAK4 apps, no parallel path; the OAK-D apps keep it as their cameras' model); the camera chain's
suppression stays on the camera, no PC step mid-chain; TIMING.md follows `.claude/rules/docs.md`.
