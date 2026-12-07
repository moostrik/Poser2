# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## A. Perception's health

Each producer meters its own stream ([PERCEPTION.md](PERCEPTION.md#perceptions-health)), but perception has no verdict
of its own: a model that falls behind shows only in its own group. The cameras have one pinned light (`CameraHealth`)
and the drops have one (`modules/panel/server.py`, `drops`); perception is the stage between them.

1. **One perception light, pinned, on the camera light's logic.**
   - Today a perception stream that falls behind shows nowhere on the main panel **(seen)**. `CameraHealth` holds the
     logic such a light needs, for the cameras only (modules/camera/camera_health.py).
   - `HealthLight` (`modules/utils/health_light.py`) is that logic, over a Protocol, `HealthPart`: a `name`, a
     `health` (`Verdict`) and a `reason`. On each update it gives:
     - the worst part's verdict, gray counted as green;
     - gray for `START_TIME` after its first update;
     - one log line as a part turns worse;
     - the reasons of the parts that are off.
     It holds no settings: each light writes its own. It serves the rig level only: `CameraHealth` over the cameras,
     `PerceptionHealth` over the producers.
   - A camera's own light, the worst of its parts (`CameraParts`, modules/camera/camera_status.py), stays as it is,
     and so does `CameraPart`.
   - `CameraStatus` stays as it is: other code reads its parts' verdicts, its video's rate and its mount deviation
     **(seen)**. It gets the `HealthPart` shape: a `name` (the camera's), and its `verdict` is renamed `health`
     everywhere, one word with `StreamMeter` and the panel field. The readers: `camera_health.py`, and the tests
     `oak4/tests/test_retry.py`, `camera/tests/test_camera_status.py` and `webcam/tests/test_camera.py`.
     `CameraHealth` keeps `CameraHealthSettings` and its label "camera", and takes its verdict from `HealthLight`,
     with each camera's status as a part. This touches the camera's code: the Video and Camera thread is told before
     the build. Its tests: `modules/camera/tests/test_camera_health.py` and `test_camera_status.py`.
   - `PerceptionHealth` (`perception_health.py`) takes the producers' meters as its parts, each handing its verdict
     from the object, never from its `Field.DISPLAY` value. A `StreamMeter` has `name`, `health` and `reason`
     already **(seen)**; the join hands its meters as the others do. Its settings, `PerceptionHealthSettings`, hold `reason` and
     `health`, labeled "perception", and are pinned in every app; in white_space it holds its pose model. In smile,
     which has no camera light, it stands beside "drops". It is updated on the render tick, as the camera light is.
   - Drops are not counted here: every perception stage already adds its drops to the one tally behind the "drops"
     light, which names the stages that dropped. A second count would be a parallel system **(deduction)**.
   - Docs: UTILS.md, `HealthLight`; CAMERA.md, *The cameras' health*, links to it; PERCEPTION.md,
     *Perception's health*.
   - Check: a `test_health_light` in utils (worst verdict, gray at start, one log line as a part turns worse), the
     camera tests, a `test_perception_health`, the apps' tests and pyright. Matthias judges the panel himself.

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

## Rules topic A touches

- A stage that drops an item shows the count to the user: the drops stay in the one "drops" light
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it
- Prefer a shared class that holds only what all its users have: `HealthLight` holds only the logic both lights use
- Use no synonyms for one concept: `CameraStatus.verdict` becomes `health`
- Keep `Field` descriptions to one short line of panel text: what the value is and its unit
