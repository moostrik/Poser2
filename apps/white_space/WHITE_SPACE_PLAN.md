# white_space's plan

What is next for white_space.

## A. The recorder

With the app's refactor, tested with the refactored app; how the recorder
works is in [RECORDING.md](../../modules/recording/RECORDING.md):

- A1. A white_space recording of the new layout played by hand, beside the old ones, which play as they are.

## B. The session mode

- B1. The session mode goes: never used or needed (his word, 2026-11-24). `SessionModeSettings` and
  `statemachine.settings.session`, `StateContext.session`, the session transitions in `statemachine/states.py`
  (INTRO and PLAY on time, END without its wind-back), the session-mode text in `docs/STATES.md`, the `session` block
  in `public.json` and `studio.json`, and the session cases in `test_state_machine.py` **(seen)**.
  Checked by `test_state_machine.py`.

## C. Checks at the rig

- C1. The refactored app is not yet checked at the rig, Matthias there:
  - live and back to back with `main`: its camera threads only hand over (under 1 ms per frame at p95), every sync
    runs the pose step, the pose latency and the light's tick no worse than on `main`, its tests pass
  - the playhead's smoothing (`playhead.tracking`, `speed_smoothing`) against the motor's phase: on `perf_counter`
    its error is 0.26° at p95 at 32 rpm against 4.3° on `monotonic` (simulated with the motor's own code,
    2026-11-13), so the smoothing may be stronger than it needs

## Questions

- A plan view: `R` and the azimuth drawn on a floor plan, a way to read the installation now that the metres are
  calibrated?

- IDLE_INTRO is not meant to be a steady look (his word, 2026-11-24): today it returns IDLE's mix (`beam_playhead`
  1.0, `beam_blue_sound` 1.0) and differs only in sound **(seen**: `IdleIntroState` in `statemachine/states.py`,
  `docs/STATES.md` S3**)**. What it moves toward, over how long, and what it does when done and no one is hit yet?

- The panorama's rows and the tracker's reach read-outs come from a lens made from `fov`, the same for all four
  cameras (`source_lens`, `frame_window`, `RigSync._coverage`), while each camera's warp takes its own factory
  lens **(seen)**. So the full height is 1104 rows for the made lens against 1136 to 1168 for the units, and the
  read-outs (`feet_from`, `hands_from`) do not show a unit's own edge, such as the 22.5 px black at unit F124's
  left **(seen**: open log, 2026-11-27**)**. Should the read-outs take each camera's real picture edges at open?
  Found by the camera thread, 2026-11-28; nothing is wrong in the show's picture.

- white_space's seams with each unit's own lens, compared by eye with the shared lens before (Matthias). Unit F124's
  lens reaches 61.3° left of its center, so at `fov` 127 its left edge near the horizon is about 22.5 px black
  (open log, 2026-11-27) **(seen)**; whether that shows at its seam, and whether `fov` or the overlap answers it,
  is open.

- `fov` is the panorama's scale, degrees per column, set once for the ring, and sits as a setting of each camera
  **(seen)**. Does it move to a group of the ring's own, or stay while it is in nobody's way?

- A camera without factory lens data cannot make its strip of the panorama; today it warps with the lens made
  from `fov` **(seen)**. Should it refuse to open, with an error that names it?

- Should the panoramic tracker and the cylindrical reprojection become part of white_space instead of the modules
  (Matthias)? white_space is the only app that uses them **(seen)**: the tracker is `modules/tracker/panoramic/`
  (`PanoramicTracker`, `Rig`, `RigSync`), drawn by `modules/render/modules/tracker/panoramic/`; the cylinder is
  `CylindricalReprojection`, `cylindrical_view`, `warp_reprojection`'s CYLINDRICAL branch and `fov` in
  `modules/camera/geometry/`, and only white_space's `main` hands its cameras `projection` CYLINDRICAL (`PROJECTION`,
  with `setup.fov` as the strip width). Shared in part
  **(seen)**: `TiltCorrection` (OAK4, deep_flow, low_flow) builds a `cylindrical_view` when its `projection` is
  CYLINDRICAL, `straight_field` reads a `CylindricalReprojection`, the OAK-D's warp takes `projection` as the
  app hands it to the camera, and the pose features `bbox_azimuth` and `distance` are filled by the panoramic tracker;
  perception's upload reads only `Reprojection`. The tracker, the panorama drawing and the light calibration
  (`TestCalibration`) assume the cylinder without reading `projection` **(seen**: `RigSync` calls
  `warp_reprojection` with its default**)**.

## Open

- `statemachine/states.py` reads the wind-down layer's `progress` reading through `LightSettings`; a `Field.DISPLAY` value is for the user, so the layer hands its progress on another way (CLAUDE.md Settings).
- the render's panorama compositor, grid and marks read the tracker's `RigSettings` readings (`parallax_radius`, `overlap`, `angle_bottom`, `angle_top`); a `Field.DISPLAY` value is for the user, so the tracker hands them on another way (CLAUDE.md Settings).

## The rules it touches

- `CLAUDE.md` Testing, rely on running the real-time system for integration: A1, C1
- `CLAUDE.md` API evolution, remove obsolete pathways instead of leaving parallel legacy ones: B1
- `CLAUDE.md` API evolution, keep settings files in sync with code changes: B1
