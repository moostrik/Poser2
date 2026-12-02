# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## G. Tidy what F built (scan, 2026-12-02, proposals)

1. **One protocol for the two segmenters.** low_flow holds `Segmenter | CameraSegmenter` and a second field
   `segmentation_settings` of either settings class only to read `enabled` (`apps/low_flow/main.py`) **(seen)**. A
   `Protocol` in `segmentation` for what both offer (`start`, `stop`, `submit`, `add_segmentation_callback`,
   `settings.enabled`) removes both unions (CLAUDE.md Types: Protocol or ABC as appropriate).
2. **The panel shows only the route's mask group.** `PcGroup` shows `segmentation` (RVM) and `camera_segmentation`
   whichever route runs **(seen)**; the one not running is greyed out, as values that exist on one side only are.
3. **`CameraSegmenter`'s inbox is bounded.** Its `Stage` runs with `size=None`, an unbounded inbox shared by crop
   batches and masks **(seen)**; if the GPU stalls it grows without end **(deduction)**. Keyed by item kind (masks per
   camera, batches), each with a bound and the drop counted, as the other stages.
4. **`add_pose_chain` returns once.** Two `ModelChainOutputs` returns differ only in `masks` and `nms_settings`
   (`modules/camera/oak4/pipeline.py`) **(seen)**; one return with those None without the suppression.

## Owed

- low_flow's camera route live on the OAK4, with a player.
- low_flow's two masks compared in the fluid by eye (Matthias): `-sim` with `replay` off, `pose_producer` `CAMERA` (the
  camera's mask, 13 to 17 ms later than RVM's) against `PC` (RVM), TIMING.md "low_flow's mask from the camera: the build".
- deep_flow's replay: its poses' way is new, and the plan's runs had none of it.
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

## Open

- A better people finder than YOLOv8n on the camera: YOLO26n finds and keeps players better but brings poses 3 to 4 ms
  later (TIMING.md); YOLO26n without its mask head first (Matthias, 2026-12-02).
