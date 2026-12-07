# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## Owed

- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `device` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).
- LowMeasure holds PC poses, unstraightened, and is to be re-recorded through the OAK4; until then the CAMERA runs feed
  it to the camera.

Open question: should a reader of finished images hear a dropped image as missing? Today neither a queue drop nor a
failed upload wait reaches it **(seen)**.

Open question: the player selector's `stay.timeout` (on the PC and the camera) and the panoramic tracker's
`lost_timeout` are one concept, a lost player's lifetime, under two names **(seen)**. Should they share one name?
