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

Changes that rename or reshape what a recording holds, gathered here so they are made at once, with one
conversion of the recordings on disk (hd_trio's -sim and HDgamma's research ones) (Matthias, 2026-12-09).

- The `readings` track goes: it is one bag of three things a frame carries, the IMU's tilt and roll, the sensor's
  exposure and ISO, and in a fed run its source frame **(seen, `track_codec.py`, `frame.py`)**, while the camera's
  settings keep these as parts. A recording follows the parts: an `imu` track (tilt, roll) and a `sensor` track
  (exposure, ISO), each named after its part and written by a camera that has that part, and a `source` track (chunk,
  frame) only in a fed run. `FrameReadings` goes the same way: the frame carries each part's values. Everywhere:
  camera, recording, replay (the IMU part holds the recorded tilt and roll), the converters, the documents and the
  glossary.
- `apps/hd_trio/research/convert_recording.py` writes the `imu` and `sensor` tracks too: the old layout has none,
  so each frame gets an empty row, as a camera that reported nothing records. Without it a converted
  recording lacks a track hd_trio's -sim would ask for **(seen)**. Until then hd_trio's player plays the color only
  (`main.py` `played`); with the batch it asks for the `imu` and `sensor` tracks again.
- One converter that keeps each packet's display order on old and new ffmpeg (hd_trio's plan, topic A,
  [HD_TRIO_PLAN.md](../../apps/hd_trio/HD_TRIO_PLAN.md)): built before the batch, so the one conversion is right; the
  research recordings, converted on the older ffmpeg, need no conversion for it.

## Rules it touches

None.
