# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## Owed

- low_flow's camera route live on the OAK4, with a player.
- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `pose_producer` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- deep_flow's replay: its poses' way is new, and the plan's runs had none of it.
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

## Open

- A better people finder than YOLOv8n on the camera: YOLO26n finds and keeps players better but brings poses 3 to 4 ms
  later (TIMING.md); YOLO26n without its mask head first (Matthias, 2026-12-02).
