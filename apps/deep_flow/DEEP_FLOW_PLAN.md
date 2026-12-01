# deep_flow plan

What is not built in `apps/deep_flow`. **(seen)** is read in the code or a file, **(deduction)** is inferred.

## A. Only the camera's poses

Written 2026-12-01 at 01bc1072; go of 2026-12-01. Decided with Matthias: the PC's way to the poses leaves
deep_flow; the old recordings are not kept working, one without the camera's poses shows none. `modules/perception`
and the PC route of low_flow, hd_trio and white_space stay.

- **A2. The models go.** Problem: `apps/deep_flow/data/models` holds nine engines nothing reads since the PC route went,
  820 MB, files on this PC and not in git: `rtmpose-l_384x288_fp16`, `rtmpose-m_256x192_fp16`, `yolov8n_coco_480x384`,
  `_512x416`, `_640x512`, `rvm_mobilenetv3_256x192`, `_384x288`, `_512x384`, `_1024x768` (`_fp16`). No other app reads
  from that folder **(seen)**. To do: delete them, Matthias' decision of 2026-12-01; waits for his yes to the deletion
  itself, as it cannot be undone.
- **A3. The runs.** Problem: a replay on recorded poses and the live wiring are only seen in the app. To do, on his go,
  with `setup/settings.json`: deep_flow `-sim` on `20261201-160724_DeepMeasurement`, about 1 minute; then the same recording fed to the
  OAK4, `replay` off for the run, about 30 s. Not run by this plan: live on the OAK4 with a player, it stays owed until
  Matthias is at the studio.

  Check: a pose on every frame with a player in the replay, on every frame of a player the camera picked when fed (the
  perception monitor, `pose_pipeline` target 50 fps), no drop after the start, depth and flow as before.

The rule of PC stages: camera.md's "Prefer a PC stage for every stage a camera runs on its device, depth aside" stays as
it is (Matthias, 2026-12-01). deep_flow goes against it by decision: the camera's pose chain is its only way to
its poses.

## Rules topic A touches

- CLAUDE.md Running code: "Run a test of the app or a GPU harness only on the user's go, and only what the plan names" (A3)
- CLAUDE.md Plans and commits: "A plan step that is checked by a run or a test is one commit" (A3)
