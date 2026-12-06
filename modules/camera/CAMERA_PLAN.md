# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. A recording's tracks come from what the app built

Today recording decides which tracks exist. `Track` lists every app's kinds and its values are the `.mkv`'s stream
indices (`ChunkReaders` reads stream `int(track)`, while `merge_chunk` packs only the tracks present) **(seen)**, so a
chunk without depth that holds a later image track loses it **(deduction)**. `ChunkInfo` holds a bool per kind, the
frame line a field per kind, `RecordingJoin` a stream per kind with a filler for depth only and a guess that a camera
sends no depth, `Recorder` a `depth` flag and a writer per kind, the hand-over maps only color and depth, and
`replay.Camera` plays the camera pipeline's poses beside the camera's frames, so `CameraPerception` special-cases a
replay **(seen)**. How depth is packed into a picture (millimeters in 3 mm steps, 12 bits) sits in `modules/video`
**(seen)**.

Who owns what: a track belongs to the producer that makes it, the camera (color, depth, confidence), the app's camera
pipeline (tracklets, players, poses, masks) or a PC stage (poses); the producer alone knows what its data needs. The
app decides which producers it builds. The installation's user decides how hard lossy streams are compressed and on
which chip. Recording only moves named pictures and lines.

- **A1. Producers declare their tracks, and the chunk holds them by name.** Problem: no producer says what it makes;
  recording knows it for them, and the layout is tied to `Track` and its kinds. One step, as the camera can import
  recording only once recording imports no camera. A
  `TrackHeader`, in `modules/recording` with `TrackCodec`, the protocol of a producer's round trip (its items encoded
  into its tracks' pictures and lines and decoded back), names one track: its name, its kind (a picture or a line), the producer's fixed info of it (the camera's
  size, lens, mirror, straightened, depth alignment and step), for a picture its pixel format and its fidelity, and how
  a capture takes it: it completes the capture (color, depth, confidence) or follows it, a later one ending the wait
  (tracklets, poses, masks). The fidelity is the producer's: exact (lossless, for data that must come back bit for bit), lossy at the quality
  its data needs (depth's today's `-q:v 10`), or lossy at the recorder's quality, for a picture that is only looked at
  (color). Each producer gives the headers of what it was built with (the camera its depth only when depth is open)
  and the round trip of its items to its tracks' pictures and lines and back, run on the writer's and the reader's
  threads, never its own: the camera its frames and their readings (the depth packing moves here from
  `modules/video`, and with it `StreamWriter`'s depth taken by `uint16` and `StreamReader`'s `depth` flag: a writer
  and a reader take the pixel format their track's header names), the camera pipelines and the PC pose stage their
  tracklets, players and poses. One item may fill
  several tracks (a depth frame its depth and confidence). The app hands the recorder the headers of what it built. `RecordingJoin` keeps a stream per header, completes a capture with
  the tracks that complete it, waits for the ones that follow, and fills a picture that never came with an empty one of
  its format. `Recorder` opens a writer per picture track: `modules/video` picks the codec that holds its pixel format
  at its fidelity (lossless when exact, HEVC for 12 bits), on the recorder's chip; `keyframe_interval` stays the
  recorder's, one for every stream so they seek together. `merge_chunk` writes each stream's title, its track's name.
  Each line track is a jsonl of its own, named after the track (`poses.jsonl`), attached to the `.mkv` under that name
  (today's attachment is named by its temp path) or beside an `.mp4` chunk's clip as `<cam>_<track>_<chunk>.jsonl`
  (`parse_name`, `metadata_beside` and `finish_unmerged`, the crash's merge, follow): its header on the first line, then
  one line per sample with its capture time and latency, a sample that never came absent. The recorder writes one line
  track of its own, `captures`: the chunk's info (the fps and the picture tracks' headers) on its first line, then one
  line per capture, its frame number in the pictures, its capture time and the latency of each picture track that came (absent: it never came, and the hand-over leaves its filled picture out; null: none was recorded, as for a converted chunk's depth); the headers go into the `.mkv`'s tags too,
  where `RecordingFolder.probe` reads a folder's tracks without a scan. A sample's capture time is its capture's,
  so data and pictures match by time without our player. A sample is written with its capture, so it lands in its
  capture's chunk at a cut. `ChunkInfo` loses the bools and the camera's fields; `FrameMetadata`'s field per kind and
  `ChunkReaders._unplayed` go: the player reads only the line tracks the app plays, each parsed line by line when
  first read, as today, and a cut-off last line is left out per file; `video.read_attachment`, which reads the first
  attachment only, reads one by its file name. The reader finds a stream by its title and
  decodes a picture to the format its consumer asks (color as NV12, BGR or gray: today's `Player` `gray` and `nv12`);
  the hand-over hands a capture's named pictures and the samples at its time, as a `Capture`, recording's own type in place of
  `ClipFrame` and `ClipInfo`, which leave `modules/camera`, and `SourceFrame`, the recorded frame a capture is, is
  recording's too. The app hands the player the same headers it hands the recorder, its needs. At a folder's open and
  at each chunk the player compares them with the chunk's headers by name, kind and pixel format; a track that is
  needed and missing plays as never arriving, and the player's health names it, amber with its reason ("<folder> holds
  no <track> track"), logged once per open; play goes on with what the recording holds. An `.mp4` chunk holds one picture track, as today; `RecorderSettings.container`'s description says so. `Track`, `IMAGE_TRACKS`, `chunk_tracks`, `_empty_depth` and the color-only guess go. Layout version 3;
  `scripts/convert_recording.py` converts deep_flow's `20261203-114356_DeepMeasurement`, low_flow's
  `20261206-201530_LowMes` and smile's `20261121-194424_Oak Test_v2` (its -sim default) once: the streams by stream copy,
  titled, and the one jsonl split into `captures` and a jsonl per line track. It stays a script that converts any other
  version 2 folder when it is wanted; no other recording is converted here. low_flow's -sim default (`settings.json`,
  `wave_test.json`) moves from its copy of `20261203-114356_DeepMeasurement` to `20261206-201530_LowMes`. The version 2 reader and its kept-file test
  (`test_version_2`) go; a version 1 color clip, without metadata, plays as it does. `replay.Camera` and its settings move to
  `modules/camera/replay`, its subject being the camera, decode through the producers' round trip and emit as today.
  Recording then imports only `modules/video`, `utils` and `settings`, none of `modules/camera` and `modules/pose`, so
  the camera and the producers import it and the imports run one way; `.claude/rules/camera.md`'s path
  `modules/recording/replay/**` goes with the move (a rule-file edit). Checks: each producer's round trip in its unit
  tests; an exact gray track written and read back bit for bit, on the recorder's chip; the recording's unit tests, the player's, the replay's and the round trip's among them, the video's, and the
  fed cameras' `test_clip_input`; ffprobe shows the titles and the attachments by
  track name; deep_flow -sim on `20261203-114356_DeepMeasurement` and low_flow -sim on `20261206-201530_LowMes` play
  every track, a recording made live has the app's tracks only, and low_flow -sim on a folder without players shows
  that reason in the player's health.
- **A2. Replay goes back by producer.** Problem: `replay.Camera` plays the pipeline's poses, and `CameraPerception`
  takes them by `isinstance` and joins no masks while replaying; the hold by latency treats poses apart and picks the
  camera's latency by position. `TrackReplay`, in `modules/recording`, is the one replay: it plays one producer's
  tracks of one camera, pictures and lines alike, each item decoded through that producer's `TrackCodec` and handed out
  at its recorded latency after its capture, and no sooner than the item before it, on a thread of its own that waits on
  a `utils.Waker`. A track without a recorded latency plays at its capture, held only by that order. Which tracks
  come as one item the codec says. `replay.Camera` becomes a thin wrapper that presents the camera's tracks (its
  frames and its tracklets, each through its own `TrackReplay`) as a `CameraSource`: its readouts, tilt and
  reprojection, with no playback of its own. A pipeline's tracks (poses, later low_flow's masks picture and slots line)
  go to callbacks the app wires, the poses to the pose producer as the live pipeline's `add_poses_callback`, and the
  `isinstance` goes. Each producer's items go out on their own thread, as live, so their order across producers is not
  fixed. The color still feeds a live camera (`ClipSource`) at its capture where the app asks. A1 and A2 are built as
  one commit, checked by one round of runs. Checks: `TrackReplay`'s unit tests, a following gray picture track among
  them; deep_flow and low_flow -sim show the same readouts as before.
- **A3. Every user and document.** Problem: the call sites hold `Track` and fixed stream numbers. The five apps' `main.py`
  (`TRACKS`, `Recorder(depth=...)`, `expect_tracks`), deep_flow's and low_flow's `camera_perception.py`, the scripts
  (`depth_align_check.py` stream 1, `gpu_input_timing.py` stream 0, `apps/deep_flow/scripts/view_check.py`
  `int(stream)`, `oak4_probe.py`, `perception_parity.py`, `recording_motion.py`), and the fed cameras'
  `oak4/clip_input.py` and `oakd/clip_input.py` with their tests, follow A1 and A2 in their commits;
  RECORDING.md and VIDEO.md (its Depth section moves to `modules/camera/CAMERA.md`) describe the tracks. RECORDING.md
  describes the file for outside tools: the streams by title, the attached jsonl per track and `captures`, how to get
  them out (`mkvextract`, `ffmpeg -dump_attachment`), and how depth's codes become millimeters by its header's step.
  Its versions section says an older layout is converted by `scripts/convert_recording.py`, not read.

The masks stay in LOW_FLOW_PLAN.md: after A2, with `TrackReplay`, low_flow's camera pipeline declares its masks picture, at the fidelity it chooses, and a slots
line that follow the capture.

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

- A document describes what is built; what is not built is in the plan
- Inside a package, prefer writing code that does the same once
- Its files each hold one class or one subject, named after it
- Prefer composition over inheritance for runtime assembly
- Prefer a shared class that holds only what all its users have
- Prefer one settings class for a component's own settings
- Components take their settings object (or a `Group` of it) in the constructor, never as a global
- Settings connect the user and a component, not two components
- Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from settings
- A panel holds the settings of its classes, a group each, in the order of its pipeline or execution
- Within a group, prefer the fields in the order the code uses them
- When a settings path reads wrong, fix the structure it comes from, not the name
- `oak_device/` holds only code that reads the same on depthai 2 and depthai 3
- The same setting has the same name on every camera
- Keep settings files in sync with code changes
- Remove obsolete pathways instead of leaving parallel legacy ones
- A stage that drops an item shows the count to the user
- Its `__init__.py` holds what other packages use
- Fix a problem where it is made, not where it shows
- A thread that waits for a moment waits on a `utils.Waker`; a wait's timeout (`Event.wait(t)`, `Queue.get(timeout=t)`) ends on Windows' 15.6 ms tick
- The camera's thread runs only the camera (A1)
- A camera is agnostic of the stages before and after it (A1, A2)
- Prefer clean breaks over deprecation windows (A1)
- `apps/` may import `modules/`; `modules/` must never import app code (A1)
