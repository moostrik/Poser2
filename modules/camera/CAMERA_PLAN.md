# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. Record the rest and say what is missing

Who owns it: the join decides how long a capture waits for each track and what makes a capture; the recorder writes
what came, fills what did not, counts and warns. The producers declare their tracks once, from what the app built, but
a producer that is built can still send nothing: a detector switched off, a model that failed to load, a camera
without depth **(deduction)**. The rule is playback's: record the rest and say what is missing.

- **A1. A silent track is not waited for.** Problem: a declared track that never sends holds every capture of its camera
  until `KEPT` (16) newer ones wait. One that follows the capture (tracklets, poses) makes every capture go out 320 ms
  late, without it. One that completes the capture (depth, confidence) loses the whole recording, as nothing is recorded
  before its first sample. A track that stops later holds each capture the same `KEPT` before it goes without it.
  None of it is counted or warned of **(seen, `RecordingJoin._release`, `_give_up`, `_take_capture`)**. To do: in
  `RecordingJoin`, a track of a camera is silent once `KEPT` captures of that camera were made since its last sample,
  or since the recording's start. A capture is not held for a silent track: it goes out at once without it, and the
  captures line marks it never came. Its next sample ends the silence. A track that only starts a few captures late
  stays as today (those first captures dropped), as it never reaches `KEPT`. The join hands each capture that went out
  without a silent track to the recorder, by camera and track; the recorder counts it in its drops
  (`DropWarning('Recorder captures', 'without <track>')`) and logs once when a track goes silent and once when it
  sends again, naming camera and track ("Recorder: camera 0 sends no depth, recording without it").
  The recorder fills a picture that did not come as today, from the track's last picture zeroed
  (`Recorder._picture`), so a completing track that stops later is filled and marked never came. A completing
  track that never started in the recording has no picture to fill from: its captures stay unrecorded, as today,
  but the join lets them go itself (`_take_capture`, before the track's first sample) at once and counted, where
  today they wait `KEPT` and go unnamed; the recorder never gets one, so its encode-fault drop is not reached. Checks: the join's unit tests: a following track that never
  sends lets captures go at once after `KEPT`, counted; a completing track that stops is left out of the captures
  after `KEPT`, counted; a silent track that sends again is waited for again; a late start within `KEPT` drops its
  first captures as today. The recorder's unit test: a declared depth that never sends writes no capture, counts
  each as without depth, logs the silence once, and logs no encode fault.
- **A2. The silent tracks on the panel.** Problem: after A1 a silent track shows only in the log and in the drop
  count. To do: a `Field.DISPLAY` on the recorder's settings naming each camera's silent tracks ("0: depth"), empty
  when none, written by the recorder at its update. Checks: the recorder's unit test of the readout through a silent
  track and back.

The checks are unit tests and pyright; no app run, as only the join and the recorder change **(deduction)**.
RECORDING.md's rules table follows.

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

## Rules it touches

- CLAUDE.md Concurrency: "A stage that drops an item shows the count to the user" (A1)
- CLAUDE.md Data pipeline: "A stage that drops an item hands on its result as missing" (A1)
- CLAUDE.md Composition and wiring: "Fix a problem where it is made, not where it shows" (A1)
- CLAUDE.md Settings: "A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it" (A2)
