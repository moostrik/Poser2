# hd_trio's plan

What is next for hd_trio, the app in [HD_TRIO.md](HD_TRIO.md): bring it in line with deep-flow's refactored modules,
step by step, module by module, then install it on location. **(seen)** marks what was read in the code (deep-flow at
cdd06cc4b), **(deduction)** what is inferred.

`main` is the hd_trio running at the museum, the working version; deep-flow is the target. Each pipeline is rebuilt
in turn: camera and perception, flow and render, pose. low_flow is the example. The three OAK-D cameras, one player
each, one fluid per screen, the sequencer's states, the intro figure, the Art-Net bars and the OSC to Max stay what they
are; old `.h5` pose recordings are read only by the research converter (h5py), and hd_trio writes none
(his card 2026-12-09). The OAK-D keeps its reprojection (rotation, mirror, warp, not cylindrical). It need not look
as it does today. Each topic moves its own settings into the tab of main's section that builds it, in the data's order
(camera, perception, pose, flow, sequencer, render, inout), and updates the documents it makes stale.

## A. The simulator's health

1. **The simulator's health in the camera health.** Problem: in -sim a recording that lacks a track the app plays
   (`intro_1` without `segmentation_masks`, with `replay_masks` on) turns the simulator's health amber with the
   reason (`Player._compare` writes `PlayerSettings.health` and `reason`), but the camera health, the pinned light,
   does not show it: `CameraHealth` combines the cameras' statuses, and a replay camera's parts (`CameraParts`:
   video, depth, IMU) do not include the player; so the only sign was a late picture **(seen)**. The gap is in shared
   code, so every app with a simulator has it: deep_flow, low_flow, white_space and hd_trio build their replay
   cameras and `CameraHealth` the same way **(seen)**. Fix: `replay.Camera` hands `CameraParts` the recording as its
   part (`CameraParts`' `device` slot, a `CameraPart`: name `recording`, the player's health and reason), so each
   replay camera's status, and the camera health with it, shows a recording that lacks a track; `ReplayFeed` gains
   what the part reads. Video and Camera (owner of `modules/camera` and `modules/recording`) told. CAMERA.md and
   RECORDING.md follow. Check: camera and recording tests, a replay camera's status amber with the player's reason;
   pyright; every app's tests.

## B. Panel order

1. **The order of the render, camera, perception and simulator cards.** Problem: hd_trio's tabs come in `SetupSettings`' field order,
   camera, perception, pose, flow, sequencer, render, panel, inout, and the render tab's cards in `RenderSettings`'
   order, the viewports last (`viewports` after `stage`, `freeze_frame`, `view_pose`, `silhouette`, `window`)
   **(seen)**; he wants the viewports first in the render tab and the sequencer after the render (2026-12-09). Fix:
   `SetupSettings.sequencer` moves below `render`; `RenderSettings.viewports` moves to the top. Each app has its own
   `RenderSettings` (deep_flow and low_flow keep their viewports last, white_space has none), so no other app
   changes **(seen)**. `OakGroup.camera_health` moves to the top of hd_trio's camera tab, above `requested_fps`, and
   `PerceptionGroup.perception_health` to the top of its perception tab, above `runtime`.
   In `PlayerSettings` (`modules/recording`, every app's simulator card) `health` moves first, and `step_back` and
   `step` after the timeline (`in_out`); every app's simulator card changes with it; Video and Camera told. The
   settings files load by name, so only a new save's order changes **(deduction)**; HD_TRIO.md's sentence placing
   the sequencer's tab "after the viewports and before the render" follows. Check: hd_trio tests, the recording
   tests and pyright; the settings files load without warnings.

## On location (later)

The refactored app goes to the site PC, which runs the old hd_trio until these pass (Matthias, 2026-12-06).

- **The camera test.** Problem: hd_trio's cameras on location (OAK-1 W, IMX378 at `P1080`) have not run the
  refactored camera code; its lens intrinsics are asked for the full sensor width while the mode reads the middle
  3840 of 4056 columns, so the focal is about 5 % short **(deduction)**; the fix is the camera plan's (its Open,
  [CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). To do at the first open: each unit's `lens:` line reads
  about 92°, a straight edge stays straight from side to side, the frame rate and drops per camera on the pinned bar
  hold over a sequencer run, and a live recording with `mirrored` on (a live frame comes with `flip_h` on, which a -sim clip
  does not) plays back by hand with its poses on the figure.
- **The security and system audit.** Problem: the site PC runs unattended for weeks and has not been checked
  since the old app was installed **(site fact)**. To do, written down per item in HD_TRIO.md's install section:
  Windows and driver updates held as smile's rig is (README, "New PC"); what starts at login; automatic login and
  the account it uses; remote access in use, its accounts and passwords; the firewall's open ports, only what the
  installation needs (OSC to Max, Art-Net) on its network; the antivirus's exclusions; power and sleep settings; the
  clock's time source; disk space and where the logs and recordings grow; the installed Poser2 commit and venv.

## The rules it touches

- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`)
- Rely on running the real-time system for integration: A, the on-location camera test
