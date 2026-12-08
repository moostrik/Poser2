# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. One file per track, data as CSV

Who owns it: recording owns a chunk's layout (`modules/recording/chunk.py`); each producer's codec owns its columns.

- **A1. A chunk is one file per track: pictures as `.mp4`, data lines as CSV.** Problem: a chunk is an `.mkv` of
  every picture track with the line tracks attached inside it, or one color `.mp4` with the lines as files beside
  it (`Container`): two layouts, and getting a track out of an `.mkv` needs `mkvextract` or ffmpeg maps **(seen,
  `chunk.py`)**. The lines are JSON records, which a spreadsheet or R does not open as a table. To do: every track
  of a chunk is its own file, `<cam>_<track>_<chunk>`, in every app. A picture track is an `.mp4`: HEVC as today
  (the depth 12-bit lossless), tagged `hvc1`, written fragmented in temp so a crash leaves it readable, and at the
  chunk's end copied (stream copy, no re-encode) into a plain `.mp4` with its index and frame count, the step where
  the merge runs today; a fragmented file has no frame count, so `probe()` counts packets and seeking is slow
  **(deduction)**. The merge into one `.mkv`, the attachments, the tags and the `container` setting go, with its
  keys in deep_flow `settings.json`, low_flow `settings.json` and `wave_test.json`, hd_trio `studio.json` and
  `umu.json`, `Smile.json`, and the field in smile's `cam/settings.py` **(seen)**. A line track is a `.csv`: one
  row per frame, and per player or track where a frame holds several, named columns, an empty cell for NaN (a pose:
  `frame, timestamp, track_id, nose_x, nose_y, nose_score, …`). The producer names the columns in its line track's
  `TrackHeader`, so the header row is known when the chunk starts and the reader knows them; each codec writes and
  reads its own columns. `captures.csv` holds per frame its time, each picture track's latency, and per line track
  whether it ran on that frame, as "not run" and "nobody" both give no rows. What holds for the whole chunk (the
  tracks' headers) is one `<cam>_headers_<chunk>.json`. The layout is version 2 (his word); version 1 clips
  (white_space's show clips) still play. `convert_recording.py` keeps its own reading of today's layout, since the
  player's goes, and converts today's four (deep_flow DeepMeasurement, low_flow LowMes, hd_trio intro_2, smile Oak
  Test_v2), pictures by stream copy. `archive/` and `old/` stay as they are. RECORDING.md follows, its reading
  section with `pandas.read_csv` and how to read the 12-bit depth (ffmpeg or PyAV, not OpenCV's default reader);
  VIDEO.md's line that a camera recording's color part is an `.mkv` changes. The recordings folders and `/temp/` are
  already ignored by git as a whole, so `.gitignore` needs no line. Checks: the recording, player, camera and pose
  codec tests, each codec's round trip through its CSV; deep_flow and low_flow -sim play their converted recording.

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

- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones" (A1)
