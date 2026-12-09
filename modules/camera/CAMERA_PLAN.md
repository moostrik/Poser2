# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. One converter, one ffmpeg

- **A1. One converter: hd_trio's version 1 clips and the collected batch.** Problem: two converters exist,
  `scripts/convert_recording.py` for layout 3 and `apps/hd_trio/research/convert_recording.py` for hd_trio's
  version 1 clips (10 s clips and pose `.h5`), each with its own timestamp rewrite, packet check and hashing; the
  stream hash fix went into one only, and `setts` breaks on ffmpeg 9.1 in the research one **(seen by HD Trio)**.
  Layout 3 is stale: on iAAi only the three originals of converted copies hold it (deep_flow DeepMeasurement, low_flow
  LowMes, smile Oak Test_v2) **(seen)**. To do: one converter with two readers, hd_trio's version 1 and today's
  layout (for the collected batch below). The machinery that knows no layout and no kind of track goes in
  `modules/recording`: the writer, the stream copy, the timestamp rewrite and a packet check that compares data and
  pts/dts. Each reader sits where it may import the producers' codecs it reads: today's in `scripts/`, hd_trio's
  version 1 in `apps/hd_trio/scripts/` (recording imports no camera or pose, a module no app).
  `scripts/convert_recording.py` stays the entry point, its layout 3 reading goes; the three layout 3 originals move
  to their app's `recordings/old/`, and `apps/hd_trio/data/intro/20260826-002802_intro` (a pose `.h5` only, from the
  dropped recorder) to `intro/old/`. hd_trio's research pass (poses, masks) stays in `apps/hd_trio/research/` and
  calls the converter. Timestamps: on 9.1 `setts` with `time_base` evaluates in the input time base, so the
  expressions go through `TB`: `dts=N/(FPS*TB)`, `pts=(N+(PTS-DTS)/DURATION)/(FPS*TB)`, `duration=1/(FPS*TB)`,
  `STARTPTS`/`STARTDTS` likewise (exact on intro's first clip, HD Trio), FPS the rate the result is stamped at. Then
  hd_trio's `data/test_video/test_0..4` are converted again from `test_video/old/v1` (intro to test_0, intro_1..4 to
  test_1..4, with `in_out.json`), stamped at 30 fps (the video and the capture times alike, frame i at i/30 s), not
  their true 23, the system's own rate, the slight speed-up accepted; the research set keeps its 23 (Matthias,
  2026-12-09); the present ones move to `test_video/old`. white_space's version 1 clips play as they are and need
  nothing. Built on iAAi (HDgamma's research conversion stands as it is), before or with the collected batch.
  Checks (iAAi holds only 9.1): hd_trio's version 1 clips convert with packet data identical to today's test_0..4,
  and every timestamp exactly i/30 (i/23 for a research recording); the recording tests.

- **A2. One ffmpeg build, 9.1, on every PC.** Problem: `scripts/install_ffmpeg.ps1` takes gyan.dev's latest
  release (9.1 or newer) on each install **(seen)**, and ffmpeg versions change what our code gets: `setts` reads its
  time base differently on 9.1, and builds before 9.1 hang in d3d12va on H.264 whose size is not a multiple of 16. So
  two PCs installed a month apart can convert or decode differently. To do: the script downloads gyan.dev's versioned
  9.1 full build (its GitHub release archive, `ffmpeg-9.1-full_build.7z`, its address confirmed first, a deduction today) and refuses any other version, the one
  version a constant in the script; modules/video logs the ffmpeg version once at start. Changing the version is a
  plan step of its own, with the video and recording tests run on the new build. HDgamma gets the same build when it
  is updated (Matthias, 2026-12-09). Checks: the script run on iAAi, where tools\ffmpeg already holds 9.1, keeps it;
  the video tests.

- **A3. The encoder check tries what the recorder writes.** Problem: `encoder_works` (`modules/video/encoder.py`)
  tries a one-frame H.264 encode, and `pick_encoder` and the recording tests trust it **(seen)**, while a recording
  writes HEVC, and depth as 12-bit HEVC. On a PC whose iGPU refuses 12-bit HEVC (HDgamma: hevc_qsv refuses p012le
  **(seen by HD Gamma)**) the check passes, the depth track is never written, and the tests fail instead of skipping.
  To do: the check tries the codec and pixel format a track will be written in; a track whose format the chosen
  hardware refuses is written on the CPU (12-bit HEVC through libx265) and logged once; the tests skip on the check
  for the format they record. Checks: the video and recording tests on iAAi.
- **A4. The seek test checks what the player needs.** Problem: test_in_out's `test_a_seek_finds_both_streams_whole`
  asserts color and depth share their keyframes **(seen)**, a rule of the one-file layout before; each track is now
  its own file seeked on its own, and every track lands exact at the encoder's own keyframes (Flow Fluid3D, 039fe652b).
  To do: the test asserts that a seek lands on the same frame in every track instead. Check: the recording tests.

- **A5. The collected format changes, made at once.** Problem: what a recording holds has three faults (below),
  and each fixed alone would convert the recordings on disk again. To do, in one build with A1:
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
  - A box is named the same in every track, `box_x, box_y, box_width, box_height`; a fraction of the image (or of
  the box, for a pose's points) carries no suffix, a pixel value `_px`. Only the tracklets and players change (their
  `x, y, width, height` **(seen, `track_codec.py`)**); poses and segmentation boxes stay as they are. RECORDING.md
  says once which frame of reference each track's values are in (Matthias, 2026-12-09).
  The layout stays version 2: renames and the split change names, not what a column means (RECORDING.md's version
  rule); the converter knows a recording from before by its `readings` track. Every recording in today's layout is
  converted once (deep_flow DeepMeasurement_v2, low_flow LowMes_v2, smile Oak Test_v2_v2, hd_trio intro_2_v2 and
  test_0..4; HDgamma's research set when it is updated). Checks: deep_flow, low_flow, smile and hd_trio -sim play their
  converted recordings with green camera health; the camera and recording tests.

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
recordings on disk (Matthias, 2026-12-09). Today's are A5.

## Rules it touches

- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones" (A1)
- CLAUDE.md Packages: "A script sits in a `scripts/` folder: the repo's, or its app's when only that app uses it" (A1)
