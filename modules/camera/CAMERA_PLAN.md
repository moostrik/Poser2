# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## Open

- smile's `CameraSettings` extends `VimbaCameraSettings` to add its sources and groups, the one app class left that
  extends a camera's class **(seen)**. Does the Vimba become a group of smile's camera class (its keys then under
  `camera.vimba`, `vimba.Camera` handed the group), and now or when the Vimba is reworked?
- On location, hd_trio (OAK-1 W, IMX378 at `P1080`): the lens intrinsics are asked at the mode's size from the full sensor
  width, while the 1080/4K modes read the middle 3840 of 4056 columns, so the focal is about 5 % short **(deduction)**. Fix:
  ask the intrinsics for the part of the sensor the mode reads (the call's crop corners). Check at the first open there:
  the `lens:` line reads about 92° and a straight edge stays straight.
- `ImageAlign` gets a GPU backend: Luxonis's open PR 2212 (depthai-core, develop) adds `ImageAlign.setBackend`
  (CPU, GPU, AUTO) on RVC4. GPU is an OpenCL forward shift, nearest wins, with a 1-pixel hole fill; a fused CPU path is
  said to beat the DSP; depth is also rescaled into the target camera's z **(site fact, not read here)**. Today's 3.12.2
  runs it on the DSP, +8 ms **(measured)**. When released: the CPU and GPU backends measured against the PC's alignment,
  and the 10 to 20 px widening checked again.
- The OAK4 is to run standalone, as an OAK App **(site fact)**. Depth alignment then needs a home: `ImageAlign` is
  the only alignment on the camera and fattens near objects ([Depth](oak4/OAK4.md#depth)), and its firmware cannot be
  changed. The options are to keep sending raw depth with its `DepthAlignment` to a PC that runs `DepthAlign`, or to
  run the same reprojection as a host node on the camera's CPU, whose speed for 144,000 points a frame has not been
  measured. A Script node is too slow for it **(deduction)**. Nothing to do until the OAK App is planned; its first
  step then is that measurement.
- OAK4 video from a mono sensor: missing today **(seen)**, `add_camera` opens only `SENSOR_SOCKET` (CAM_A, the
  IMX586) as NV12 color, the exposure ranges are the IMX586's, and the OV9282s (CAM_B, CAM_C) are the depth's. On the
  settings side it is a sensor group with the exposure group and no color group, as the OAK-D's mono sensor has; the
  refusal of a mono sensor, removed when each OAK got its own sensor group, comes back as that choice then. Not built
  until an app needs it.

## Recording format changes, collected

Changes that rename or reshape what a recording holds are gathered here and made at once, with one conversion of the
recordings on disk (Matthias, 2026-12-09).

### A. One model for what a recording holds

A recording is a set of named tracks, each one kind of data from one producer, declared by it with its format; a
sample carries its capture time. Missing data is never a made-up value: a track not recorded does not exist, a frame
without a value has no sample, a value partly unknown is NaN. A track or column added keeps the version and needs no
conversion; a rename or a change of meaning is collected here and converted once. The version marks only the layout
(how tracks are stored and timed); a reader per version gives the same model, a version 1 clip being a recording with
one track, color, untimed. A replay stands in for the producer that made the recording, with the parts the
recording holds, and judges missing data as that producer does live. Most of it holds today **(seen)**; these steps make the rest hold.

1. **The camera's state is one track, `camera`.** Problem: one record per frame of the camera itself (tilt, roll,
   exposure, ISO) is split over two files, `imu` and `sensor`, which a reader (and a scientist) opens together
   **(seen, `CameraTrackCodec`)**. Do: `CAMERA_TRACK = 'camera'` with columns tilt, roll, exposure, iso, written by
   `camera_row(imu, sensor)`; `line_imu` and `line_sensor` read their columns of it; `ImuReading` and `SensorReading`
   stay separate classes; RECORDING.md and CAMERA.md name the `camera` track where they name `imu` and `sensor`. Users: `modules/camera/track_codec.py`, `oak4/clip_input.py`, `oakd/camera.py`
   (`recorded_imu`), `scripts/depth_align_check.py`, `scripts/gpu_input_timing.py`, `scripts/oak4_probe.py`, the
   tests. Check: camera, oak4 and recording unit tests.
2. **The `source` track goes.** Problem: written in fed runs, read by nothing; deep_flow and low_flow leave it out of
   what they play **(seen, `deep_flow/main.py:74`, `low_flow/main.py:93`)**. Do: remove `SOURCE_TRACK`,
   `SOURCE_COLUMNS`, `source_row`, `CameraTrackCodec`'s `source` flag and the `fed` codec argument and track filter in
   both apps. `CameraFrame.source_frame` stays: the fed OAK4 pairs its frames by it and the player's back buffer keys
   on it.
3. **A column missing from an older file reads as an empty cell.** Problem: a reader takes a column the file was
   written without as an error (`line_imu` reads `row['tilt']` after checking with `get` **(seen)**), so adding a
   column would force a conversion. Do: the codecs' line readers read cells with `get`, a missing cell as empty;
   RECORDING.md "The versions" says: a track or column added keeps the version and needs no conversion, older
   recordings simply lack it; a rename or a changed meaning raises it or is converted once (this section).
4. **A replay stands in for the producer that made the recording, and judges as it does live.** Problem: the
   player judges every recording against the app's track list and goes amber for a track it lacks
   (`Player._compare` **(seen)**), though only the part that uses a track knows whether its absence matters: hd_trio's
   test clips (version 1, color only, already straight) show amber for a tilt nothing needs **(seen)**. ROS 2 bags,
   depthai's replay node and MCAP readers play what the file holds and leave the judgement to the consumer
   **(site fact)**. Do:
   - Player: `_compare`, `_lacking` and their amber and reason go; the app's track list only chooses what is
     decoded; the player's health keeps its own faults (a chunk refused or unreadable).
   - Replay camera (`modules/camera/replay/camera.py`): `RecordingPart` goes; its parts stay as built: the imu
     readout is green without a reading (`ImuReadout.check` **(seen)**), the video and depth meters judge their rates
     as live.
   - OAK-D and OAK4 fed a recording: unchanged; a raw recording without the `camera` track is a sensor without an
     IMU, warped at view tilt, as today **(seen, `oakd/camera.py` `_set_clip_orientation`)**.
   - `TrackReplay`, the stand-in for a producer, judges what it hands on: one that gets no item from the recording
     while playing writes its reason ("camera 0 poses: none") into the simulator's light, amber; no new panel group.
     Today it has no health **(seen)**, so without this hd_trio at `perception.source` RECORDING, and deep_flow's and
     low_flow's pose replays, would lose their only warning for an empty recording.
   - Docs: RECORDING.md "Playing" (the player's comparison and its amber) and "The versions" table ("every track the
     app needs and it holds"); the replay camera's docstring ("The recording is a part too").
   Check: player and replay unit tests (a version 1 case, a recording without the `camera` track); hd_trio `-sim` on
   test_1 starts green (a short start, no camera).
5. **The converter writes the model.** Problem: old hd_trio recordings convert with an empty `imu` and `sensor` row
   per frame, a made-up record of readings never taken **(seen, `apps/hd_trio/scripts/version_1.py:197`)**; the
   readings split writes `imu`, `sensor`, `source`. Do: `version_1.py` writes color only; `scripts/convert_recording.py`
   turns the old `readings` track into `camera` (tilt, roll, exposure, iso) and drops its source columns; the four
   recordings converted on 2026-12-09 (DeepMeasurement, LowMes, Oak Test, intro_2) are converted again from the copies
   with the `readings` track in `old/` (`<name>_v2`; intro_2's in `apps/hd_trio/data/intro/old/`), pictures stream-copied, the `_v2` folders replaced. HD aiia's three research test
   recordings in `apps/hd_trio/data/recordings` (written with empty `imu` and `sensor` rows) are converted again from
   their originals in its `old/`, and the HD aiia thread runs its offline pass on them after (a few minutes). HDgamma is
   not touched; its one final
   conversion takes this. Check: converter tests; each converted recording's packet check passes; deep_flow and
   low_flow `-sim` start green on theirs (a short start, no camera).

Rules it touches: "Remove obsolete pathways instead of leaving parallel legacy ones" (source); "Fix a problem where it
is made, not where it shows" (a missing track judged by the part that uses it); "A stage treats a missing value the same whatever
its cause" (missing column = empty cell).
