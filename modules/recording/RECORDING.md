# Recording and playback

How a camera's frames, its tracklets and the host's poses are recorded and played back, so `-sim` runs an app on a
recording without a device, with the camera's own tracklets and live's poses, at their timing. This document holds
the design and its reasons; how each part works is in its module's docstring:

| Part                         | Module                                                               |
|------------------------------|----------------------------------------------------------------------|
| what a chunk holds           | `chunk.py`                                                           |
| a capture's items together   | `recording_join.py`, `modules/utils/capture_stream.py`               |
| writing                      | `recorder.py`, `modules/video/stream/stream_writer.py`               |
| playing                      | `player/player.py` and [its parts](#the-players-parts)               |
| the camera of a recording    | `replay/camera.py`                                                   |
| the poses of a recording     | `replay/camera.py`                                                   |

The threads a frame goes through after it are deep_flow's ([INPUT_THREADS.md](../flow/INPUT_THREADS.md)). What is
next is in [RECORDING_PLAN.md](RECORDING_PLAN.md).

**(deduction)** marks what is inferred from the code, **(site fact)** what was told; the rest is in the code.

## What is recorded

A recording holds the images as the camera delivered them, and only what its playback plays. The OAK4's color is
straightened and mirrored by the uploader, live and in -sim alike, at `PC` and at `CAMERA`, where the camera straightens
its models' copy only, so its video's correction can still be tuned on a recording. The OAK-D straightens on the device
(`warp_mesh.py`) and bakes its rotation and mirror into the warp, setting no mirror flag, so hd_trio's clips play
mirrored in any player, as shown. `ChunkInfo.straightened` says which: true for a chunk whose video was straightened
when delivered, by its camera or at an earlier recording, false for one still to be straightened. The recorder takes it
from the chunk's first frame (`CameraFrame.straightened`), which every camera backend and the replay camera set, so a
recording of a recording played says what the first one did; a frame's `mirror` is stored with it, and its readings, from which replay builds the reprojection
again through the app's rotation, the recording keeping none. Straight means straightened and mirrored, so a chunk that says
straight and holds a mirror is refused when it opens, by name, for a replay and a fed camera alike; a chunk without info
counts as straight, as nothing is straightened again without it. A recording's depth is on its own view, never straight.

The tracklets and the poses are always in the straight image, the one the models see, as labels live in a dataset's
rectified frame: the recorder takes the tracklets after the uploader has straightened them with the frame they were
found in (`TrackletStraightening`, in either uploader), the camera's own and the PC detector's alike; the OAK-D's from
its warp and the OAK4's at `CAMERA` are straight as delivered. It takes only those marked `straightened` (an error otherwise), and a chunk keeps
no mark for them: they are straight by its layout. Playback hands them on marked `straightened`, so nothing straightens them again. An OAK4 recording
whose tilt is tuned anew so plays its tracklets and poses on the old straightening; the PC detector and the pose model
make fresh ones ([the recorded poses](#the-recorded-poses)).

Every part carries its capture time (`timestamp`) and the moment the backend handed it over (`arrival`), on
`perf_counter`. Their difference, the latency, is stored with the part, so a replay hands each part on as late after
its capture as it came live.

A recording is a folder named after its start time (and the panel's `name`), with a counter (`-2`, `-3`) when a
recording of that second has the name already. Its chunks are in the recorder's `container`:

| `container` | Files per camera and chunk                        | Holds                                             |
|-------------|---------------------------------------------------|---------------------------------------------------|
| `MKV`       | `<cam>_<chunk>.mkv`                               | color, depth, its confidence, metadata attached   |
| `MP4`       | `<cam>_C_<chunk>.mp4` and `<cam>_M_<chunk>.jsonl` | color, and the metadata beside it; no depth       |

An `MP4` chunk's clip plays in any player, h264 at a constant `fps`; a frame lost live is a frame missing from it, so
another player shows the rest a frame early **(deduction)**, while ours plays the recorded times from the `.jsonl`.
With depth asked for (the recorder's `depth`), `MP4` records color and warns once. An `MKV` chunk holds:

| Track / part  | Holds                                                                                           |
|---------------|-------------------------------------------------------------------------------------------------|
| `VIDEO`       | color, the camera's encoder (`video_encoder`, `video_codec`)                                    |
| `DEPTH`       | depth, uint16, `depth_step_mm`, `DEPTH_CODEC` on `DEPTH_HARDWARE`, the same `keyframe_interval` |
| `CONFIDENCE`  | the depth's confidence, with every depth track, gray 8-bit HEVC on the iGPU, no B-frames        |
| tags          | the info line's values                                                                          |
| attachment    | the metadata, one JSON line each (`.jsonl`)                                                     |

A recording's word for a timed sequence of one kind of data is a track, the container's and the player's term:
images, depth, confidence, tracklets and poses (`Track`). The image tracks are the file's streams, `Track`'s value
each one's index in it; `FrameType` is the camera's, which has no confidence. They are written apart and merged by
stream copy when the chunk ends, which re-encodes nothing and takes moments; the info line goes into the tags too,
where any tool can read it.
The confidence keeps its own track, as the depth's empty chroma cannot hold it: `hevc_qsv` encodes 12 bits only as
4:2:0, which halves it to 240 × 150, and 4:4:4 only up to 10 bits, which would take the depth from 3 mm to 12 mm
steps. Every image track shares `keyframe_interval`, so a seek, which goes to a color keyframe, lands whole in all
three; a track with its keyframes elsewhere would come back with its references missing. A chunk with
depth always has its confidence (`confidence` in the info line).

The metadata, attached or beside, is the same lines:

| Where      | What                                                                                     |
|------------|------------------------------------------------------------------------------------------|
| info line  | `version` ([The versions](#the-versions))                                                |
| info line  | width, height, the lens (`intrinsics`), `fps`, the depth's alignment                     |
| info line  | `depth_step_mm`: the unit of the depth track's values; 3 in a chunk without it           |
| info line  | `depth`, `confidence`: the chunk holds a depth track, and its confidence                 |
| info line  | `tracklets`, `poses`, `players`: the chunk holds those tracks (`Recorder.expect_tracks`) |
| info line  | `mirror`: still to be mirrored, as in `CameraFrame`                                      |
| info line  | `straightened`: the video was straightened when delivered                                |
| per frame  | its number, `timestamp` (the capture)                                                    |
| per frame  | tilt and roll (°), exposure (µs), ISO (`FrameReadings`)                                  |
| per frame  | `video_latency` (s): the frame's arrival minus its capture                               |
| per frame  | the tracklets: `id`, `status`, `roi`, `age`, `track_id` (the slot, or null); an old      |
|            | recording's `keypoints` are skipped                                                      |
| per frame  | `tracklet_latency` (s): their arrival minus their frame's capture                        |
| per frame  | `poses`: per `track_id`, the box (x, y, width, height) and the points (17 × x, y, score) |
| per frame  | `pose_latency` (s): the poses' arrival minus the frame's capture                         |
| per frame  | `source_frame`: the chunk and number of the recorded frame it is, from a camera fed one  |
| per frame  | `players`: per slot, the players a camera that picks its players held: `track_id`,       |
|            | `status`, `roi`, `timestamp`, `created_at`, `last_active`, `device_id`, `device_age`     |

- One line per frame, always, so a line's place is its frame's number.
- The info line declares the chunk's tracks at its first frame, as a container declares its tracks at its start: a
  chunk recorded with poses has a poses track however many poses came.
- One rule for every track of a line: `null` is a value not there, at the level it stands. A track's `null` is a frame
  not sampled (no tracklets of it came, no pose set of it came), a `null` in an entry a value missing (a pose's points the
  model did not give, a tilt without an IMU reading); an empty entry is a frame sampled with nobody in it. JSON has no
  NaN, so a missing number is `null` too, read back as NaN. A frame whose pose set came, with one player whose pose
  model batch was dropped:

  ```
  {"frame": 7, "timestamp": 12.5, "readings": {"tilt": null, "roll": null, "exposure": 8000, "iso": 400},
   "video_latency": 0.01, "tracklets": [], "tracklet_latency": 0.033,
   "poses": {"0": {"box": [0.1, 0.2, 0.3, 0.4], "points": [[null, null, 0.0], ...]}}, "pose_latency": 0.05}
  ```
- A recording made before keeps its `NaN`, which is read.
- The poses are the producer's, as it hands them on: each pose's crop as its box and the pose model's points in it. The box goes with
  the points, so a replay does not depend on the box smoother and predictor reproducing live's box: the predictor
  reads time, and a replay's stamps are not live's arrivals.
- The source frame matches the frames of two recordings made of one, each fed to the camera.
- Not recorded: the reprojection, the rotation and `view_tilt` (a playback makes its own, from the recorded tilt, the
  app's rotation and its `view_tilt`), the camera pipeline, the camera's settings, the depth's latency
  (the player hands a frame's depth with its color).
- The in and out markers are the recording's, in `in_out.json` in its folder, so they survive a restart and a change
  of settings file; not in the chunks: a recording is many chunk files, ffmpeg changes a file's tags only by writing the whole file anew, and `mkvpropedit`, which
  edits them in place, is not installed.

### The versions

The format is locked: every later version keeps reading these, and a recording made keeps playing.

| Version | What it is                                             | Its mark                                | Plays                                       |
|---------|--------------------------------------------------------|-----------------------------------------|---------------------------------------------|
| 1       | a color clip alone, `<cam>_C_<chunk>.mp4`              | no metadata                             | color, its frames as stored, paced at `fps` |
| 2       | the layout described here, as `.mkv` or `.mp4`         | `version` 2 in the info line and tags   | every track it holds                        |

- A field added keeps the version; a field whose meaning changes raises it.
- A field the reader does not know is skipped, and named once in the log.
- A chunk of a version the reader does not know, or with metadata and no `version`, is refused, and the log says why.
  `scripts/convert_recording.py` makes version 2 of a recording with metadata and no `version`, without its poses, whose
  lines do not tell a frame not cut from one with nobody in it.
- A test holds each version: `test_mp4` plays version 1, `test_version_2` reads and plays a version 2 chunk kept as a
  file, which is never recorded anew.

## Recording

deep_flow records live and in -sim alike. A replay is recorded again as the replay camera hands it on, with the
recording's poses. Fed to the OAK4 (`replay` off) it is recorded with the camera's tracklets and poses of it, so a
recording without poses gets them by being fed once. The recorder sits behind the live path: the app hands a camera's frames to the uploader first, and the
recorder takes the tracklets from the uploader, straightened, the camera's or the PC detector's, whichever the app
uses. A camera's frames wait for tracklets when the camera's detector or the PC detector is on, and a replay's, and for
the recording's poses, when the recording it plays holds them.

The rules the recorder keeps, each with its reason:

| Rule                                                                 | Why                                                                                   |
|----------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| Completeness first: a capture waits for its items                    | a recording is played many times; the live `PerceptionFrameJoin` puts latency first   |
| No wait is timed: an item of a later frame says this one's never comes | every track comes in the order of capture, so the order settles it without a clock  |
| At most `KEPT` captures wait per camera                              | the one case order cannot settle: a track that stopped                                |
| An item a camera never sent is not waited for                        | a camera without depth, tracklets or poses records beside one with them               |
| A camera's first capture waits for the items the app says it sends   | before its first tracklet nothing shows them coming (`Recorder.expect_tracks`)        |
| A pose set names its images, with nobody in it too                   | an empty set is the capture's as any other, and one never made is not written as one  |
| Each camera is joined in its own order                               | the order between cameras is not kept live either                                     |
| The items are matched on the join's own thread, from one inbox       | the threads they come on only queue them, a camera's among them                       |
| The join's inbox is not bounded; its length shows on the panel       | a recording needs every item; `HELD` bounds what waits after the match                |
| A capture is dropped whole, before any part of it is written         | a chunk's color, depth and metadata then count alike, so frame `n` is one capture     |
| One bound for what waits for the encoders, in bytes, for all cameras | a bound per queue grows with the cameras                                              |
| A split cuts every camera at one capture time, in one pass           | the cameras' chunks start and end at one recorded moment, so a play runs through it   |
| The recorder splits its own chunks, every `split_seconds`            | one recorder writes every camera and track; a recorder it shares `split` with cuts too |
| Chunks only with `ChunkSettings`, which an app hands the recorder    | a measurement of a minute or two is one file; a show's long recordings are chunked    |
| A stop drops a split still waiting                                   | every camera ends at the same chunk: the player plays chunk `n` of all together       |
| On stop, the captures waiting are settled by the frames after it     | their tracklets and poses still come, after the last frame taken                      |

What a capture went without was lost upstream, where it is counted; the join writes the capture without it, a color
frame whose depth never came with an empty depth (0, no depth; confidence 0) from the camera's last, so a depth
chunk's frame `n` stays one capture; a depth whose color frame never came is not written. The captures the recorder
drops, for its bound or for a depth that came without a confidence (a fault, logged once a recording), are the stage `Recorder captures`. The join's inbox shows as `join_queued`, and is warned of once a recording past three items (frame, tracklets, poses) of
`KEPT` frames per camera: the join's thread is then a whole `KEPT` window behind, where captures leave without their
items anyway **(deduction)**. An encoder
that dies ends its writer and the recording; a recording that cannot start says why once and is given up. What a
crash left unmerged is merged beside the next recording.

| Constant            | Value | What                                                                              |
|---------------------|-------|-----------------------------------------------------------------------------------|
| `KEPT`              | 16    | captures waiting per camera: 320 ms at 50 fps, three times the slowest pose       |
| `STOP_WAIT`         | 1 s   | a stopping recording takes the parts its last captures wait for                   |
| `SPLIT_WAIT`        | 1 s   | the cameras wait for each other at a split, then every camera is cut anyway       |
| `HELD`              | 1 GB  | what waits for the encoders: some 6 s of four cameras with depth **(deduction)**  |

## Playback

`Player` plays a recording folder between the panel's in and out markers, on one clock, the recorded time
(`PlayClock`). An app names the tracks it plays once, in its main, and hands them to the player's constructor:
deep_flow the images, the depth, its confidence, the tracklets, the poses and the players; low_flow the images, the
tracklets, the poses and the players; white_space and hd_trio the images and the tracklets; smile the images. When a
folder opens, the player reads the tracks it holds from camera 0's chunks, an `.mkv`'s tags or an `.mp4`'s info line,
with no scan (`RecordingFolder.probe`, `Player.held`): a folder holds a track when one of its chunks does, and a chunk
without it plays nothing for that track. What a folder holds is read anew each time it opens and never saved; one
warning per open names the app's tracks it does not hold.

The player plays every track of the app's that a chunk holds: the readers decode the app's image tracks, the
confidence only with its depth, the hand-over hands on those, and a frame's tracklets, poses and players are None
where the app does not name them (`ChunkReaders.frame`), as in a chunk without them. `Player.plays` says whether a
camera's frames play a track: the app's, and held by the chunk they play from. The rules it keeps, each with its reason:

| Rule                                                                       | Why                                                                              |
|----------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| A frame is handed over at its recorded capture, whoever listens            | the latency is the camera's; a frame lost live leaves its gap                    |
| One origin for every camera and track, from the earliest first frame       | cameras that started apart or dropped unlike frames play in step                 |
| A frame's tracks go out together, stamped with its capture on the clock    | downstream takes time from the frame, as live                                    |
| A frame's capture is on the origin its moment was last read on             | a catch-up as it goes out would stamp it after its send                          |
| A frame's VIDEO goes out before its DEPTH                                  | its readings set up what the depth of the frame uses                             |
| A reader that falls behind moves the origin for all, as far as it is late  | one stall moves the clock once, and the cameras stay together                    |
| A frame's wait follows the clock                                           | a catch-up while it waits moves its moment too, so the chunks keep their order   |
| The next chunk carries the clock on and plays as soon as it is loaded      | its readers hold each frame until its moment, so no camera's first frame is late |
| A loop carries the clock on, its first frame one period after the last     | nothing that waits is dropped, and the stamps run on as at a chunk change        |
| A seek, a scrub or another folder starts the clock anew, and is told       | the replay camera drops what waits (`add_jump_callback`)      |
| Each camera's frames go out under its own lock, in chunk and frame order   | a camera never waits for another's; a frame older than one gone out is dropped   |
| A dropped frame, unpaired or out of order, counts on the panel and warns   | the stage `Player frames`                                                        |
| A camera plays the tracks its chunk has                                    | a color-only camera plays beside one with depth                                  |
| A depth frame goes out with its confidence, None where the chunk has none  | the confidence rides on its depth, never paired with another frame's             |
| The markers, a seek and a scrub are places on camera 0's frames            | the other cameras play the same recorded moment, found by time                   |
| A play starts when every reader's first frame is in                        | its clock starts with nothing to catch up                                        |
| A track whose load failed does not play, logged                            | no frame waits for it                                                            |
| A chunk without a color reader is skipped; with none left the player stops | the player never waits for a load that failed                                    |
| A stop ends a reader's decoder                                             | a decoder that stalled cannot hold the player                                    |

The cameras of a rig run unsynced, so a camera's frame of one round is up to half a frame period from camera 0's.
Each camera plays its frames captured from half a period before camera 0's first frame of the range to half a
period after its last; a range from a chunk's start or to its end takes every camera's whole, where the recorder
cut them all at one time. How far the cameras play apart is `drift`, the recorded capture times of their last
frames gone out, in ms. A clip without metadata plays at `fps`.

The player goes by the chunk's image tracks (`Track`) in its readers, the frames waiting to be paired and its
hand-over, and reads the confidence gray where `ChunkInfo.confidence` says the chunk has it. The hand-over turns them
into the camera's clip frames (`ClipFrame`): the color a VIDEO frame, the depth a DEPTH frame with its confidence,
which the replay camera puts on the DEPTH `CameraFrame`.

deep_flow's player decodes color to NV12 (`Player(nv12=True)`), as the camera hands it: half the bytes of BGR
through the pipe, and live's upload path. A chunk's metadata is read from the file itself, no process started (`read_attachment`: ffmpeg
writes the attachment before the frames); a chunk whose file cannot be read is refused, logged. It is read once and kept
for the chunk playing, the one loaded and the last played, and its lines are parsed as the frames are read, so no load holds the interpreter: a
chunk of a minute is 3000 lines, some 40 ms of parsing at once **(deduction, from the Measured 8.3 ms)**.

### The player's parts

| File                            | Class                         | Holds                                                           |
|---------------------------------|-------------------------------|-----------------------------------------------------------------|
| `player/player.py`              | `Player`                      | the thread, its states and messages, the settings, the readouts |
| `player/play_clock.py`          | `PlayClock`                   | the recorded time of a play                                     |
| `player/chunk_readers.py`       | `ChunkReaders`                | one chunk's readers of every camera, its metadata and its clock |
| `player/frame_hand_over.py`     | `FrameHandOver`               | each camera's frames handed over in order, the drift            |
| `player/recording_folder.py`    | `RecordingFolder`, `Timeline` | the folders, a folder's chunks and markers, places on them      |

## The replay camera

`replay.Camera` is a `CameraSource` without a device. Its frames come as the camera delivered them: the mirror as
recorded, depth frames with the recorded alignment and confidence, and, for a chunk not straightened when delivered,
the reprojection in the app's `projection` through its `rotation`: with the app camera's `TiltCorrection`, of the
recorded tilt past its `view_tilt` and the recorded roll on the recorded lens, else of the rotation alone. That matches live's to within `TILT_STEP` (0.25°): live makes it
from the IMU's newest tilt and roll, the recording keeps those read with the frame **(deduction)**. It takes only the groups its
parts write into (the camera's, its sensor's, its IMU's and its depth's), which it fills as a live camera does, and the app's
rotation: its lens comes with the recording.

It holds each frame back by its recorded `video_latency`, as the player hands it over at its capture: a frame goes out
that much later, no sooner than the frame before it, its depth with it; one without a recorded latency at once. A camera
fed the clips gets them at their captures, 20 ms apart in a recording of 50 fps, and adds its own latency. A jump drops
the frames that wait, as it does the tracklets.

Its tracklets are the recorded ones, at their frame's stamp plus their `tracklet_latency`: the same messages at the
same timing as live, marked `straightened` ([What is recorded](#what-is-recorded)). Of a chunk with the players track
they come with the players the camera held, as recorded, their times moved onto the play's clock as the frame's: the
replay runs nothing of the camera's, so its players start and end where the camera's did. The frames and the tracklets go out from the camera's own thread, so nothing but the hand-over runs on the player's. It
makes no data of its own and does not know what is used: an app with the PC detector
hands its tracker the OC-SORT trackers' tracklets in their place ([PERCEPTION.md](../perception/PERCEPTION.md#the-perception-stage),
[TRACKER.md](../tracker/TRACKER.md#the-oc-sort-tracker)), another model, timing and GPU load than live.

## The recorded poses

The replay camera plays the recorded poses as a camera that poses its players hands them over (`add_poses_callback`,
[PERCEPTION.md](../perception/PERCEPTION.md#the-cameras-poses)): each frame's entry as one message (`CameraPoses`), marked straight, stamped with the frame's
capture, after the recorded `pose_latency` and no sooner than the message before it, the points put in the frame by their
box. deep_flow takes them in a replay, and low_flow with its `device` at `CAMERA`, in place of the pose
model, which is then not made and not loaded. One rule for every track: the app's
settings say whose data is used, and the recording's never mixes with a model's; the PC detector's boxes over the
camera's or the recorded tracklets (low_flow's on `device` `PC`), the PC's poses or the recorded ones (low_flow's `device`).

- A frame recorded without an entry, not posed or its poses lost with its image, sends none; an empty entry is an empty
  message, which ends the player as live; a pose recorded as missing goes on without box and points.
- A recording without the poses track has none, so nobody has a pose.
- A jump drops the messages that wait.
- The poses are by the recorded `track_id`, as are the recorded players. A host tracker's players, on the recorded
  tracklets, have the same ones, as it is the same tracker on the same messages as live **(deduction)**.

The pose recorder of `modules/pose` (`PoseRecorder`, HDF5 per stage) is another thing: it records
a stage's features, for the show to play or as data. In hd_trio it records with the video: the recorder hands it the
folder, each cut's capture time once the cut is made, and the stop (`add_start_callback`, `add_cut_callback`,
`add_stop_callback`), so `pose_003.h5` is of `0_C_003.mp4`'s captures.

## The package's layout

`modules/recording` uses a camera and is not one: it depends on `modules/camera`, never the other way. A camera
that feeds recorded clips through its device (`oakd.Camera` and `oak4.Camera` with `clips`) takes them by the camera's
`ClipSource` protocol, each a `ClipFrame` whose metadata the recording's `FrameMetadata` is, with its readings and its
source frame (chunk and number) as the camera's own types. Before the first frame the player hands each camera's
`ClipInfo` once (`add_info_callback`): its first chunk's `straightened`, size, lens and mirror, the readings of the
first frame it plays, and whether it holds depth, with its alignment.

| Folder      | Role                                          | Holds                                                                          |
|-------------|-----------------------------------------------|--------------------------------------------------------------------------------|
| the root    | the file's format, a capture's items, writing | `chunk`, `recording_join`, `recorder`                                          |
| `player`    | playing                                       | `player`, `play_clock`, `chunk_readers`, `frame_hand_over`, `recording_folder` |
| `replay`    | the recording's camera                        | `camera`                                                                       |

`player` and `replay` have their tests beside them; `tests` holds the root's tests, the tests through the real
encoders (`test_round_trip`, `test_rig`, `test_mp4`), the kept version 2 chunk's and the converter's, and what the
recording tests share (`recordings.py`).

## Measured

| What                                                    | Value                        | On                                              |
|---------------------------------------------------------|------------------------------|-------------------------------------------------|
| tracklets after their frame's capture, live             | about 33 ms **(site fact)**  | P800, oak4, 50 fps                              |
| `video_latency`, median                                 | 29.7 ms                      | `20261112-124918_hands_v2`                      |
| the host, from a frame's arrival to its poses, in -sim  | median 34 ms, p95 65 ms      | the same, pose model on                         |
| parsing a chunk's metadata at once                      | 8.3 ms                       | 597 lines with poses                            |
| a player's poses in the metadata                        | about 400 bytes a frame      | five decimals **(deduction)**                   |
| the detector in -sim                                    | 1 ms a frame on the GPU      | YOLOv8n                                         |

By `scripts/pose_recording_probe.py` (gone), deep_flow with the PC's pose model, on `20261112-124918_hands_v2` (P800, one player throughout), 12 s each:

| Run                                            | Frames | With poses           | Pose latency median / p95 / max (ms) |
|------------------------------------------------|--------|----------------------|--------------------------------------|
| played with the pose model on, recorded again  | 594    | 488 (82%)            | 64.5 / 97.5 / 111                    |
| that recording played with its recorded poses  | 463    | 463, all as recorded | 72.3 / 105 / 114                     |

Both runs are of the layout whose lines held null for a frame without poses; those are batches the pose model dropped.
In the replay every pose had its recorded box and points, and the poses came about 8 ms
later after their capture than recorded: -sim's own delay on top of the recorded one. The recorded latencies hold
the live host's own delay too (the callback waits for Python's lock, up to 5 ms under a busy render)
**(deduction)**.

### File size

The OAK4's recordings ([OAK4.md](../camera/oak4/OAK4.md#recording-and-replay)), color in H.264 then.

| Source                | `video_quality` | `keyframe_interval` | Color    | Depth    | Together |
|-----------------------|-----------------|---------------------|----------|----------|----------|
| Recorded, 18.1 s      | 18              | 0                   | 7.4 MB/s | 1.8 MB/s | 9.2 MB/s |
| Same clip, re-encoded | 24              | 0                   | 1.4 MB/s | 1.8 MB/s | 3.2 MB/s |
| Same clip, re-encoded | 24              | 60                  | 1.8 MB/s | 2.1 MB/s | 3.9 MB/s |
| `P1080`, recorded     | 24              | 60                  |          |          | 10 MB/s  |

All rows have H.264 color and no confidence. The first three rows are `P720`, and the third is the H.264 setup at that size. The last row is the H.264 setup at `P1080`, and a 60 s chunk comes to about 600 MB; HEVC color makes a `P800` chunk about 17 % smaller ([Encoder load](#encoder-load)). All rows are a dark room, and the color rate at 18 is mostly sensor noise **(deduction)**.

### Encoder load

Synthetic frames, nothing written, on the configuration's PC. Speed is a multiple of real time. These are easy test patterns, so real footage runs slower and larger.

| Stream                  | Encoder     | Speed | Load                      |
|-------------------------|-------------|-------|---------------------------|
| Color, 900x720          | H.264, iGPU | 5.4x  | 18 % of the iGPU encoder  |
| Color + depth, 900x1020 | H.264, iGPU | 5.2x  | 19 %                      |
| Depth, 376x300, 10-bit  | HEVC, iGPU  | 5.9x  | 17 % more                 |
| Depth, 376x300, 12-bit  | HEVC, iGPU  | 5.1x  | 20 % more                 |
| Depth, 376x300, 16-bit  | FFV1, CPU   | 30x   | 13 % of one of 24 threads |

FFV1 is the fallback, exact and on the CPU. The second row is one H.264 picture holding both, which limits depth to 8 bits at a range fixed when recording.

On the real camera, recording: Deep Flow live over USB at 50 fps, `P800` color 992x800, `video_quality` 24, `keyframe_interval` 50, color, depth and confidence encoding at once on the iGPU, 28.4 s each, started 10 s after the first frame, the two back to back on 2026-11-21. Load is the UHD 770's engines in Windows' GPU Engine counters, 17 samples, mean; QSV's encode shows on its 3D engine and VDBOX (VideoDecode):

| Color | 3D engine | VideoDecode | Queues, max                 | Dropped | Frames, 3 streams | Chunk   |
|-------|-----------|-------------|-----------------------------|---------|-------------------|---------|
| H.264 | 29.7 %    | 5.0 %       | writers 1, recorder 2       | 0       | 1418              | 87.1 MB |
| HEVC  | 36.0 %    | 4.1 %       | writers 1, recorder 1       | 0       | 1421              | 72.4 MB |

HEVC adds about 6 points and leaves the 3D engine about 63 % free, so color records in HEVC; the chunk comes out 17 % smaller.
