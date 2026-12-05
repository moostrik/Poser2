# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by perception, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. Each app builds its own camera pipeline

Built (2026-12-05). Owed: Matthias's own look, when he next runs them, that deep_flow (live and fed) and low_flow
(CAMERA and PC) run as before; in the fed deep_flow run no depth or pose lost.

Rule: an app builds its camera pipeline from the camera's stages.

## B. What the scan found after the pipeline build

The pose stages' wiring is written out in each app's pipeline and in the probe on purpose (Matthias, 2026-12-05: each
pipeline is built as a whole; kept per app).

- B1. The placement out of the contract. Problem **(seen)**: `ReprojectionPlacement` sits in the contract
  (`settings.py`, `__init__.py`) but only `oakd` reads it; `require_placement` has no caller and is still exported.
  Fix: `ReprojectionPlacement` to `oakd/settings.py`, imported by `oakd` and its tests from there;
  `require_placement` deleted. CAMERA.md: the `reprojection_placement` paragraph to the OAK-D's section, the
  contract bullet's `require_placement` and the parts table without the two, and the OAK4's "`CAMERA` ...
  homography" wording made true (the OAK4 has no such setting; it straightens its models' copy whenever it has
  models). apps/low_flow/LOW_FLOW.md's `reprojection_placement` `CAMERA` cite fixed. Rule: remove obsolete pathways;
  its `__init__.py` holds what other packages use.
- B2. The stages in one folder. Problem **(seen)**: `oak4` has 25 loose files for the camera's parts and its stages;
  the PC halves of three stages sit in `control.py` (`DetectorControl`, `PoseCropControl`, `DepthControl`),
  `pipeline.py` mixes the camera's sources with three stages (`add_detector`, `add_pose_model`, `add_depth`), and
  the Neural Depth stage is spread over five files (`settings.py`, `sensor.py`'s `DepthModel` and `DEPTH_MODELS`,
  `pipeline.py`, `control.py`, `depth_frames.py`). OAK4.md says each stage's halves sit together. Fix: every stage in
  one subpackage `stages/` with its own `__init__.py`, its camera half beside its PC half, so each file moves once:
  `detector.py` (`add_detector`, `DetectorControl`), `nms.py`, `tracker.py`, `pose_crop.py` (with
  `PoseCropControl`), `pose_box.py`, `player_picker.py`, `pose_model.py` (`add_pose_model`), `pose_gather.py`,
  `lost_poses.py`, `slot_join.py`, `player_masks.py`, `models.py`, and `depth.py` (`add_depth`, `DepthControl`,
  `DepthModel`, `DEPTH_MODELS`; `DepthSettings` stays with the camera's settings). The camera's parts stay at the
  top, the depth part included (`depth_frames.py`, `depth_match.py`), with `control.py` (`Oak4SensorControl`,
  `frame_to_sensor`) and `pipeline.py` (`add_camera`, `add_clips`, `add_warped_clips`, `add_imu`,
  `check_projection`). `oak4`'s files import from `stages/` relatively, and `oak4/__init__.py` still hands the apps
  everything, so no app imports an internal file. Call sites: `scripts/oak4_probe.py` and
  `scripts/perception_parity.py` (they import `oak4` internals), `tests/test_parity.py`, the `oak4` tests that
  import internals. OAK4.md: the stage table, the frames sources (`add_warped_clips` missing) and the links made
  true. Check: `oak4`'s tests and the root guard tests (pyright skips tests). Rule: a package with many loose files
  groups them in folders by job; its files each hold one class or one subject, named after it.
- B3. The fed path out of the Camera. Problem **(seen)**: `oak4/camera.py` is 521 lines with 64 None checks; about
  100 lines are the fed path (`_clip_callback`, `_emit_clip_depth`, `_info_callback`, `_follow_clip`, the clips half
  of `_last_sign` and `_video_callback`, `raw_clips`, `warps`, `straightened`); `self.depth_meter` is the same object
  as `self.depth.meter`. Fix: a long-lived `ClipFeed` in `clip_input.py`, beside `ClipInput`: it takes the player's
  callbacks, holds the recording's info and the recorded depth, and owns the per-open `ClipInput`, which stays as it
  is. The mirror stays on the Camera (live use reads it too); the recorded depth keeps its own hand-over with its
  sent frame (`DepthFrames`' emit has no `sent`); `self.depth_meter` dropped. No behavior change, no thread change.
  Check: `oak4`'s tests; Matthias's fed look in topic A covers it in use. Rule: its files each hold one class or one
  subject.
- B4. The Camera's waits. Problem **(seen)**: `Camera.run`'s retry and `_watch_frames` wait on `stop_event.wait`,
  which ends on Windows' 15.6 ms tick, not on the `Waker` the camera already has (`self._wake`); `oakd` waits on its
  `Waker` with a deadline. Fix: both wait on `self._wake` with a deadline, as `oakd` does, as both run on the one
  thread; no retry wait once stop is set (`oakd`'s retry has the same 1 s stop delay and gets the same guard).
  Rule conformance only, nothing changes in use **(deduction)**. Rule: a thread that waits for a moment waits on a
  `utils.Waker`.
- B5. Small leftovers, one commit. Problem **(seen)**: `scripts/oak4_probe.py`'s `--model-pipeline` flag and
  `ProbedPipeline` (old term, and its `PERSONS`), also used by `scripts/perception_parity.py` with its own
  `--model-pipeline`; exports nobody imports (`oak4`'s `NmsNodes`, `PoseCropNodes`; the contract's
  `TrackletCallback`, `FPS_TOLERANCE`); `OakDeviceSettings.model_path`, which no `oak4` code reads, only deep_flow's
  and low_flow's `main.py`, while `oakd/camera.py` reads it through `OakCameraSettings`; "persons" in the two apps'
  `camera_pipeline.py` docstrings. Fix: the flag and enum named after the camera pipeline in both scripts, and the
  measurement table labels in OAK4.md, CAMERA.md and LOW_FLOW.md that name the flag; the four exports dropped;
  `model_path` to `OakCameraSettings` for `oakd` and to the two apps' camera settings, same key so the settings
  files keep working, and removed from apps/smile's `Smile.json` (it would log an unknown key at every load);
  `oakd`'s `ModelPipeline.PERSONS` keeps its name (the OAK-D is frozen); "players" in the docstrings. Rule: when a
  term changes, rename it everywhere; its `__init__.py` holds what other packages use; use the terms in the
  glossary.

Check for the topic: the unit tests of the packages each step touches, the root guard tests where files move, pyright
in both venvs; no app run.

## Open

- A "level" button for the IMU's zero offset, as drone autopilots do it (ArduPilot's "Calibrate Level"): with the
  camera set level, one press stores what its IMU reads as `zero_tilt` and `zero_roll`, instead of typing in
  a spirit level's result.
- On location, hd_trio (OAK-1 W, IMX378 at `P1080`): the lens intrinsics are asked at the mode's size from the full sensor
  width, while the 1080/4K modes read the middle 3840 of 4056 columns, so the focal is about 5 % short **(deduction)**. Fix:
  ask the intrinsics for the part of the sensor the mode reads (the call's crop corners). Check at the first open there:
  the `lens:` line reads about 92° and a straight edge stays straight.
- OAK4 video from a mono sensor: `add_camera` on a mono socket, given a mono sensor group; not built
  until an app needs it.
- Rebuild the camera when a start-only setting changes (pose model, fps, ...), without restarting the app.
  Today such values are copied once in the camera's constructor and only a lost camera reopens it.
- One measurement, after the remaining camera work (Matthias, 2026-11-30): the points finished on the camera
  ([OAK4.md](oak4/OAK4.md#pose-stages)) and the image sent unstraightened, fed at 50 fps with 3 players, l and m. Checked: the image's arrival on the PC in ms against the runs before (fed, l, 14.5 to 17.5
  **(seen)**; live 39.3 at 60 fps **(seen)**, but from before the warp went to the GPU **(deduction, from its date)**, so
  the live comparison also needs a run of the code before that), with and without the models beside it; the points against the PC's, 0 drops, the pose's arrival
  in ms against the w8a16 runs before (l 29.4, m 20.8) and the camera's CPU; and the crop's time split, at the sustained and the default profile: the NPU's own time from the device's DEBUG log ("NeuralNetwork inference
  took", **(seen)**) against the crop's, which also holds its ImageManip, its waits and the input's conversion. Qualcomm AI
  Hub lists RTMPose-m at 1.75 ms on this chip's NPU, the round trip here is 4.1 to 4.6 ms a crop **(research)**; no rebuild
  follows from it. The numbers go in `OAK4.md`.
- `ImageAlign` gets a GPU backend: Luxonis's open PR 2212 (depthai-core, develop) adds `ImageAlign.setBackend`
  (CPU, GPU, AUTO) on RVC4. GPU is an OpenCL forward shift, nearest wins, with a 1-pixel hole fill; a fused CPU path is
  said to beat the DSP; depth is also rescaled into the target camera's z **(site fact, not read here)**. Today's 3.12.2
  runs it on the DSP, +8 ms **(measured)**. When released: the CPU and GPU backends measured against the PC's alignment,
  and the 10 to 20 px widening checked again.
- A recording keeps no slots (`TRACKLET_FIELDS`): replayed on the PC, the tracker picks from the recorded tracklets with
  the same function **(seen)**, from another start than the camera's, so it can pick a person the camera did not pose
  **(deduction)**.
- The OAK4 is to run standalone, as an OAK App **(site fact)**. Depth alignment then needs a home: `ImageAlign` is
  the only alignment on the camera and fattens near objects ([Depth](oak4/OAK4.md#depth)), and its firmware cannot be
  changed. The options are to keep sending raw depth with its `DepthAlignment` to a PC that runs `DepthAlign`, or to
  run the same reprojection as a host node on the camera's CPU, whose speed for 144,000 points a frame has not been
  measured. A Script node is too slow for it **(deduction)**. Nothing to do until the OAK App is planned; its first
  step then is that measurement.
- white_space's seams with each unit's own lens, compared by eye with the shared lens before (Matthias). Unit F124's
  lens reaches 61.3° left of its center, so at `fov` 127 its left edge near the horizon is about 22.5 px black
  (open log, 2026-11-27) **(seen)**; whether that shows at its seam, and whether `fov` or the overlap answers it,
  is open.

## Rules it touches

- An app builds its camera pipeline from the camera's stages
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names
- Remove obsolete pathways instead of leaving parallel legacy ones
- Its `__init__.py` holds what other packages use
- Its files each hold one class or one subject, named after it
- A package with many loose files groups them in folders by job
- Inside a package, its subpackages included, import relatively
- A thread that waits for a moment waits on a `utils.Waker`
- Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change
- Use the terms in `.claude/rules/glossary.md`
- Keep settings files in sync with code changes
- A document describes what is built; what is not built is in the plan
