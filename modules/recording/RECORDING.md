# Recording and playback

How the producers' tracks of a camera (its frames, its IMU and sensor readings, its tracklets and players, the poses) are recorded
and played back, so `-sim` runs an app on a recording without a device, at the timing they came live. Recording only
moves named pictures and lines: each producer says which tracks it makes and how its items become their pictures and
lines and back (`TrackCodec`); the app hands the recorder and the player the headers of the producers it built. This
document holds the design and its reasons; how each part works is in its module's docstring:

| Part                         | Module                                                               |
|------------------------------|----------------------------------------------------------------------|
| a track and its producer     | `track.py`                                                           |
| what a chunk holds           | `chunk.py`                                                           |
| a capture's items together   | `recording_join.py`, `modules/utils/capture_stream.py`               |
| writing                      | `recorder.py`, `modules/video/stream/stream_writer.py`               |
| playing                      | `player/player.py` and [its parts](#the-players-parts)               |
| a producer's items replayed  | `player/track_replay.py`                                             |
| the camera of a recording    | `modules/camera/replay/camera.py`                                    |
| converting a recording       | `converter.py`, `scripts/convert_recording.py`                       |

The producers' tracks are in their own packages: the camera's, its tracklets' and its pipeline's masks in `modules/camera/track_codec.py`,
the poses' in `modules/perception/pose/pose_track_codec.py`. The threads a frame goes through after it are deep_flow's
([INPUT_THREADS.md](../flow/INPUT_THREADS.md)). What is next is in [RECORDING_PLAN.md](RECORDING_PLAN.md).

**(deduction)** marks what is inferred from the code, **(site fact)** what was told; the rest is in the code.

## What is recorded

A recording holds the images as the camera delivered them, and only what its playback plays. The OAK4's color is
straightened and mirrored by the uploader, live and in -sim alike, at `PC` and at `CAMERA`, where the camera straightens
its models' copy only, so its video's correction can still be tuned on a recording. The OAK-D straightens on the device
(`warp_mesh.py`) and bakes its rotation and mirror into the warp, setting no mirror flag, so hd_trio's clips play
mirrored in any player, as shown. The color track's header says which (`straightened`): true for a chunk whose video
was straightened when delivered, by its camera or at an earlier recording, false for one still to be straightened. The
camera's codec takes it from the chunk's first frame (`CameraFrame.straightened`), which every camera backend and the
replay camera set, so a recording of a recording played says what the first one did; the header keeps the `mirror`
too, and the `camera` track each frame's tilt and roll, from which replay builds the reprojection again through the app's
rotation, the recording keeping none. Straight means straightened and mirrored, so a chunk that says straight and
holds a mirror is refused when it opens, by name, for a replay and a fed camera alike. A recording's depth is on its
own view, never straight.

The tracklets and the poses are always in the straight image, the one the models see, as labels live in a dataset's
rectified frame: the recorder takes the tracklets after the uploader has straightened them with the frame they were
found in (`TrackletStraightening`, in either uploader), the camera's own and the PC detector's alike; the OAK-D's from
its warp and the OAK4's at `CAMERA` are straight as delivered. It takes only those marked `straightened` (an error
otherwise), and a chunk keeps no mark for them: they are straight by its layout. Playback hands them on marked
`straightened`, so nothing straightens them again. An OAK4 recording whose tilt is tuned anew so plays its tracklets
and poses on the old straightening; the PC detector and the pose model make fresh ones.

Every item carries its capture time (`timestamp`) and the moment its producer handed it over (`arrival`), on
`perf_counter`. Their difference, the latency, is stored with it, so a replay hands each item on as late after its
capture as it came live.

A recording is a folder named after its start time (and the panel's `name`), with a counter (`-2`, `-3`) when a
recording of that second has the name already. A chunk of a camera is a file per track, so any tool reads each one
alone:

| File                         | Holds                                                                  |
|------------------------------|------------------------------------------------------------------------|
| `<cam>_<track>_<chunk>.mp4`  | a picture track, one video stream                                      |
| `<cam>_<track>_<chunk>.csv`  | a line track, a row per sample and per player                          |
| `<cam>_captures_<chunk>.csv` | a row per capture: whether each track came, and its latency            |
| `<cam>_headers_<chunk>.json` | the version, the fps, every track's header, the recording's `info`     |

A picture track's `.mp4` plays in any player at a constant `fps`, H.264 (`avc1`) or HEVC (`hvc1`); a frame lost live is a frame
missing from it, so another player shows the rest a frame early **(deduction)**, while ours plays the recorded times
from its captures. A picture track is written fragmented in the temp folder, so a crash leaves what came before it
readable, and copied at the stop into a plain `.mp4` with its index and frame count (`finish_chunk`); a
fragmented file has no frame count ffprobe reads without a scan. The recorder writes one chunk, `000`, from start to
stop; a folder of several chunks, as old recordings are, plays them in order. The copy at the stop is a stream copy
of each picture track's whole file, on a thread per camera: the stop of a long recording copies all of it, and the
disk holds both copies until it is done.

### The tracks

A track is a timed sequence of one kind of data, named by its producer (`TrackHeader`): a picture track is an `.mp4`
of its own, a line track a `.csv` of its own, its columns named in its header. Each header says how a capture takes
its track: it completes the capture (color, camera, depth, confidence) or follows
it, a later one ending the wait (tracklets, players, poses, masks, the segmentation's masks). One item may fill several tracks (a depth frame its
depth and its confidence). The apps' producers make these:

| Track                | Kind    | Producer            | Holds                                                                                    |
|----------------------|---------|---------------------|------------------------------------------------------------------------------------------|
| `color`              | picture | the camera          | the camera's video, at the recorder's codec and quality                                  |
| `depth`              | picture | the camera          | 12-bit codes, lossy at `-q:v` 10 ([Depth](../camera/CAMERA.md#depth-in-a-recording))     |
| `confidence`         | picture | the camera          | the depth's confidence, 8-bit gray, lossy                                                |
| `camera`             | line    | the camera          | `tilt` and `roll` (°), the IMU's zero offset off; `exposure` (µs) and `iso`              |
| `tracklets`          | line    | the camera pipeline | a row per tracklet: `id`, `status`, its box, `age`, `track_id` (the slot)                |
| `players`            | line    | the camera pipeline | a row per slot of the players a camera that picks its players held                       |
| `poses`              | line    | the pose stage      | a row per `track_id`: the crop's box and its 17 points' x, y and score                   |
| `masks`              | picture | the camera pipeline | each pixel's player slot as a gray level, lossy                                          |
| `mask_slots`         | line    | the camera pipeline | a row per slot in a frame's masks                                                        |
| `segmentation_masks` | picture | the segmentation    | each player's alpha × 255 in a tile at the crop size, 8-bit gray, lossy                  |
| `segmentation_boxes` | line    | the segmentation    | a row per player in its tile's order: `tile`, `track_id`, its crop's box in image pixels |

A picture's fidelity is its producer's: exact (lossless, for data that must come back bit for bit), lossy at the
quality its data needs in the recorder's codec (H.264 or HEVC; 12 bits in HEVC), or lossy at the recorder's codec
and quality, for a picture that is only looked at. Its encode follows from its pixel format and fidelity on the
recorder's chip ([VIDEO.md](../video/VIDEO.md#streams)); a gray track is tagged full range, as its codes are, so any
reader takes them as written.
Each picture track is a file of its own with its own decoder, so a seek lands on its frame in every track whatever
their keyframes ([VIDEO.md](../video/VIDEO.md#seeks)); `keyframe_interval` 0 leaves them to each encoder. The confidence keeps its own track,
as the depth's empty chroma cannot hold it: `hevc_qsv` encodes 12 bits only as 4:2:0, which halves it to 240 × 150,
and 4:4:4 only up to 10 bits, which would take the depth from 3 mm to 12 mm steps.

A line track's file is tidy data: one row per sample, and one per player or tracklet where a sample holds several,
each with its capture's `frame` and `timestamp`, then the producer's columns. The recorder writes the captures beside
them: one row per capture, its frame number in the pictures and its capture time, then per track whether it came
(`1`, `0`) and its latency (s):

```
frame,timestamp,track_id,box_x,box_y,box_width,box_height,nose_x,nose_y,nose_score,…
212,192940.6518372,1,0.41172,0.11328,0.30898,0.85352,0.52101,0.10466,0.93125,…

frame,timestamp,color,color_latency,camera,camera_latency,depth,depth_latency,…,poses,poses_latency
0,234081.8201616,1,0.0126,1,0.0126,1,0.0219,…,1,0.0275
```

- One captures row per capture, always, so a row's place is its frame's number in the pictures.
- A picture track that did not come (`0`) was filled by the recorder with an empty picture of its format (the
  camera's last, zeroed), so the files still count alike, and the player leaves it out. A line track that did not
  come did not run on that capture; one that came with no rows ran with nobody in it.
- An empty latency is none recorded, as a sample that came with its capture.
- A sample's capture time is its capture's, so the lines and the pictures match by frame and time without our player.
- An empty cell is a value not there, read back as NaN for a number: a pose's points the model did not give, a tilt
  without an IMU reading.
- The headers name each line track's columns and the producer's fixed info of a track: the color's size, lens, mirror
  and `straightened`, the depth's alignment and its codes' `step`. `RecordingFolder.probe` reads a folder's tracks
  from them without a scan.
- The headers' optional top-level `info`, beside `version` and `fps`, holds facts about the whole recording, by name
  (a converted recording's timing, `apps/hd_trio/scripts/version_1.py`); the recorder writes none. Facts
  about one track are in its header's `info`.
- A box is named alike in every track, `box_x`, `box_y`, `box_width`, `box_height`. A value in pixels ends in `_px`;
  one without a suffix is a fraction, 0 to 1 from the top left. The tracklets', players' and poses' boxes are
  fractions of the straight image and a pose's points fractions of its box; the segmentation's boxes are pixels of
  the straight image; the `camera` track's tilt and roll are the camera's, in degrees.
- The poses are the producer's, as it hands them on: each pose's crop as its box and the pose model's points in it.
  The box goes with the points, so a replay does not depend on the box smoother and predictor reproducing live's
  box: the predictor reads time, and a replay's stamps are not live's arrivals.
- The masks are low_flow's, on its camera route only. Slot k of n is gray level round((k + 1) × 255 / n) and
  no player 0, so a level comes back as the nearest slot through the codec's error; n, `max_players`, is the masks'
  header's `slots`.
- The segmentation's masks are hd_trio's, RVM's alpha matte of each player, as the perception frame join gets them
  (`segmentation.SegmentationMasksTrackCodec`). The picture is a row of tiles, as many as one camera holds players
  (one in hd_trio), each at the crop size, a player's alpha × 255, a missing player's tile zero; every masks message
  fills the whole picture, nobody's all zero, as a picture track without a picture yet drops its capture. The line
  holds a row per player in its tile's order: `tile`, `track_id` and the box its crop was cut at, in pixels of the
  straight image, empty for a player whose mask was dropped; nobody is a sample without rows, and a set the
  segmentation did not run records no line, so the line is recorded as not come. The picture's header info holds
  `tiles`, `tile_width`, `tile_height` and `alpha_scale` (255), the line's `box` (the space) and `image_width`,
  `image_height`.
- Not recorded: the reprojection, the rotation and `view_tilt` (a playback makes its own, from the recorded tilt, the
  app's rotation and its `view_tilt`), the camera pipeline, the camera's settings.
- The in and out markers are the recording's, in `in_out.json` in its folder, so they survive a restart and a change
  of settings file; not in the chunks: a recording is many files, each finished once, at the stop. A player with
  `keep_markers` off neither reads nor writes the file, and opens each recording with the markers at its ends.

The segmentation masks are lossy at the encoder's default quality, as the color is: a mask is estimated from the
color, so it holds no finer edge than the color it comes from. Measured on one camera of a recorded hd_trio session
(v4, 3:39 at 23 fps, re-encoded on the iGPU, decoded on the CPU of HDgamma); the error in levels of 255 on the edge (0 < alpha < 255),
against the masks as recorded at `-q:v` 10:

| Codec, `-q:v`   | Size    | Edge, mean | Decode, one thread | A jump of 200 frames |
|-----------------|---------|------------|--------------------|----------------------|
| HEVC, 10        | 63.6 MB | the base   | 7.9 s              | 179 ms               |
| HEVC, 30        | 10.4 MB | 3.0        | 4.2 s              | 125 ms               |
| H.264, 30       | 12.5 MB | 2.8        | 2.8 s              | 89 ms                |
| HEVC, default   | 16.2 MB | 2.1        |                    |                      |
| H.264, default  | 18.3 MB | 2.1        | 2.9 s              |                      |

The same `-q:v` on a synthetic moving silhouette, blurred (σ 3 px) with per-frame noise on its edge, 540 × 720 as at
`P720`, 60 frames, through `hevc_qsv` on the iGPU and back, keyframes every 30; the error in levels of 255, on the
edge and where it is 0 or 255:

| `-q:v`        | Edge, mean | Edge, 99th percentile | 0 or 255, largest | KB per frame |
|---------------|------------|-----------------------|-------------------|--------------|
| 0 (default)   | 3.03       | 13                    | 35                | 9.2          |
| 10            | 0.50       | 2                     | 13                | 24.6         |
| 18            | 1.26       | 4                     | 22                | 17.0         |
| 24            | 2.41       | 10                    | 37                | 11.3         |

### Reading a chunk without our player

A line track and the captures read as tables, a player's or tracklet's row by its `frame`:

```python
import pandas as pd
poses = pd.read_csv('0_poses_000.csv')                  # empty cells as NaN
captures = pd.read_csv('0_captures_000.csv')
first = poses[poses.frame == 0]
```

Frame `n` of every picture track is the capture with `frame` `n`. The depth's codes are the luma of 12-bit HEVC,
stored as `yuv420p12le` and tagged TV range though they use the full range: a reader takes the luma plane as stored,
where a conversion to gray (`gray12le`) compresses the range and OpenCV's default reader makes 8-bit BGR.

```
ffmpeg -i 0_depth_000.mp4 -f rawvideo -pix_fmt yuv420p12le depth.raw
```

Each frame is then width × height × 1.5 uint16, its first width × height the codes. PyAV gives the same plane as
`frame.planes[0]` of a `yuv420p12le` frame **(deduction)**. The codes become millimeters by the depth header's `step`
([Depth](../camera/CAMERA.md#depth-in-a-recording)).

### The versions

| Version | What it is                                  | Its mark                     | Plays                                       |
|---------|---------------------------------------------|------------------------------|---------------------------------------------|
| 1       | a color clip alone, `<cam>_C_<chunk>.mp4`   | no headers file              | color, its frames as stored, paced at `fps` |
| 2       | a file per track, described here            | `version` 2 in the headers   | every track it holds that the app needs     |

- A track or column added keeps the version and needs no conversion: an older recording simply lacks it, a track
  as not recorded and a column as an empty cell (the codecs' line readers read each cell with `get`).
- A track or column renamed, or one whose meaning changes, raises the version or is converted once
  (`scripts/convert_recording.py`).
- A chunk of another version, or whose headers do not read, is refused, and the log says why.
- A folder of the layout before (`.mkv` chunks, `.jsonl` lines) is left out of the recordings, with a warning; nothing
  reads it.
- `scripts/convert_recording.py` converts version 1 and a version 2 recording from before its `readings` track
  became the `camera` track, each into a folder of its name in `--output`, the source only read. The pictures go by
  stream copy and every packet is checked against its source (`modules/recording/converter.py`); the readers are
  the script's and hd_trio's (`apps/hd_trio/scripts/version_1.py`).
- `test_mp4` plays version 1.

## Recording

deep_flow records live and in -sim alike. A replay is recorded again as its producers hand it on, with the
recording's poses. Fed to the OAK4 (`replay` off) it is recorded with the camera's tracklets and poses of it, so a
recording without poses gets them by being fed once. The recorder sits behind the live path: the app hands a camera's
frames to the uploader first, and the recorder takes the tracklets from the uploader, straightened, the camera's or
the PC detector's, whichever the app uses. The app hands the recorder the headers of the producers it built
(`Recorder(settings, num_cams, codecs, …)`), so a recording holds the app's tracks only. A recording starts and ends
by the settings' start and stop buttons or by `start_recording(name)` and `end_recording()`, which the buttons call,
the start with the settings' `name`, its folder's. `start()` and `stop()` are
the recorder's thread's.

The rules the recorder keeps, each with its reason:

| Rule                                                                   | Why                                                                                   |
|------------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| Completeness first: a capture waits for its items                      | a recording is played many times; the live `PerceptionFrameJoin` puts latency first   |
| No wait is timed: an item of a later capture says this one's never comes | every track comes in the order of capture, so the order settles it without a clock  |
| At most `KEPT` captures wait per camera                                | the one case order cannot settle: a track that stopped, or never sends                |
| A track that sent nothing for `KEPT` captures is silent: none waits    | a track that stopped or never sends holds no capture, until it sends again            |
| What nothing upstream counts is counted by track                       | a silent track's or a `KEPT` wait's loss shows, named, where it is made               |
| Nothing is recorded before a completing track's first sample           | a track that has not started yet does not fill every capture with an empty picture    |
| A pose set names its images, with nobody in it too                     | an empty set is the capture's as any other, and one never made is not written as one  |
| Each camera is joined in its own order                                 | the order between cameras is not kept live either                                     |
| The items are matched on the join's own thread, from one inbox         | the threads they come on only queue them, a camera's among them                       |
| The join's inbox is not bounded; its length shows on the panel         | a recording needs every item; `HELD` bounds what waits after the match                |
| A capture is dropped whole, before any part of it is written           | a chunk's pictures and lines then count alike, so frame `n` is one capture            |
| One bound for what waits for the encoders, in bytes, for all cameras   | a bound per queue grows with the cameras                                              |
| One file per camera and track, from start to stop                      | written as it goes, a file holds a recording of any length; a crash keeps its fragments |
| On stop, the captures waiting are settled by the items after it        | their tracklets and poses still come, after the last frame taken                      |

What a capture went without was lost upstream, where it is counted; the join writes the capture without it, a
completing picture that never came as an empty picture of its format from the camera's last, so a chunk's frame `n`
stays one capture; a completing item whose capture never came is not written. The captures the recorder drops, for its
bound or for an encode that fails, are the stage `Recorder captures`. A capture that went without a silent track, or
past `KEPT`, or was let go before a silent completing track's first sample, counts there too, by track (`Recorder
captures without depth`); the log says once when a track goes silent and once when it sends again, naming camera and
track, and the panel's `silent_tracks` names each camera's silent tracks. A declared depth that never sends so records
no capture, counted and named: the recorder fills a picture from the track's last, and it has none. The join's inbox shows as `join_queued`, and is
warned of once a recording past three items of `KEPT` captures per camera: the join's thread is then a whole `KEPT`
window behind, where captures leave without their items anyway **(deduction)**. An encoder that dies ends its writer
and the recording; a recording that cannot start says why once and is given up. What a crash left unfinished is
finished beside the next recording.

| Constant            | Value | What                                                                              |
|---------------------|-------|-----------------------------------------------------------------------------------|
| `KEPT`              | 16    | captures waiting per camera: 320 ms at 50 fps, three times the slowest pose       |
| `STOP_WAIT`         | 1 s   | a stopping recording takes the parts its last captures wait for                   |
| `HELD`              | 1 GB  | what waits for the encoders: some 6 s of four cameras with depth **(deduction)**  |

## Playback

`Player` plays a recording folder between the panel's in and out markers, on one clock, the recorded time
(`PlayClock`). An app hands the player the same headers it hands the recorder, its needs, once, in its main:
deep_flow the camera's with depth, the tracklets, the players and the poses; low_flow the camera's, the tracklets, the
players and the poses; white_space the camera's and the tracklets; hd_trio and smile the camera's. They only choose
what is decoded: the player plays what the recording holds, and a needed track it lacks plays as never arriving. When a
folder opens the player reads each chunk's frame count from camera 0's first picture track, with no decode
(`RecordingFolder.probe`). Only the part that uses a track knows whether its absence matters, so the
player leaves that judgement to the replay that stands in for its producer: a `TrackReplay` whose camera's captures
since the last jump held none of its items says so in the player's light, amber with its reason ("camera 0 poses:
none"), logged; the first item or the next jump clears it. The player's own faults go into the same light: a camera's
chunk refused or unreadable ("camera 0 chunk 3: …"). A folder that opens clears them all.

Its transport is the panel's: start, stop, pause, a step forward or back, a seek by fraction (the bar) or to camera 0's
frame number (`seek_frame`, for an app that sets it from code), and the in and out markers.

A chunk's readers, a picture track's `StreamReader` each, decode the picture tracks the app needs and the chunk holds, each from its own file and decoded to the format its consumer asks (color as NV12, BGR or gray); each picture says whether it is packed NV12
(`Picture`), which its 2-D shape alone does not, as gray is 2-D too. The hand-over hands each camera's capture on as
one `Capture`: its capture time on the play's clock, its pictures by track with their recorded latencies, the samples
of the line tracks the app needs at its time, and the chunk's headers. The rules it keeps, each with its reason:

| Rule                                                                       | Why                                                                              |
|----------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| A capture is handed over at its recorded capture, whoever listens          | the latency is the producer's, replayed after it ([TrackReplay](#the-replay))    |
| One origin for every camera and track, from the earliest first capture     | cameras that started apart or dropped unlike frames play in step                 |
| A capture's tracks go out together, stamped with its capture on the clock  | downstream takes time from the frame, as live                                    |
| A capture's time is on the origin its moment was last read on              | a catch-up as it goes out would stamp it after its send                          |
| A reader that falls behind moves the origin for all, as far as it is late  | one stall moves the clock once, and the cameras stay together                    |
| A capture's wait follows the clock                                         | a catch-up while it waits moves its moment too, so the chunks keep their order   |
| The next chunk carries the clock on and plays as soon as it is loaded      | its readers hold each frame until its moment, so no camera's first frame is late |
| A loop carries the clock on, its first frame one period after the last     | nothing that waits is dropped, and the stamps run on as at a chunk change        |
| A seek, a scrub or another folder starts the clock anew, and is told       | the replays drop what waits (`add_jump_callback`)                                |
| A pause holds the clock; its end moves the clock on by the paused time     | play goes on from the held frame; a held reader waits with no stall warning      |
| A step forward lets the held readers' next moment out, and holds again     | it costs one decode, not a seek                                                  |
| A step back or a paused seek loads from that frame and holds after it      | the next step forward is a held one                                              |
| Each camera's captures go out under its own lock, in chunk and frame order | a camera never waits for another's; a capture older than one gone out is dropped |
| A dropped capture, unpaired or out of order, counts on the panel and warns | the stage `Player frames`                                                        |
| A camera plays the tracks its chunk has                                    | a color-only camera plays beside one with depth                                  |
| A picture recorded as never come is left out of its capture                | its empty filler is not data                                                     |
| The markers, a seek and a scrub are places on camera 0's frames            | the other cameras play the same recorded moment, found by time                   |
| A play starts when every reader's first frame is in                        | its clock starts with nothing to catch up                                        |
| A track whose load failed does not play, logged                            | no capture waits for it                                                          |
| A chunk without a color reader is skipped; with none left the player stops | the player never waits for a load that failed                                    |
| A stop ends a reader's decoder                                             | a decoder that stalled cannot hold the player                                    |

The cameras of a rig run unsynced, so a camera's frame of one round is up to half a frame period from camera 0's.
Each camera plays its frames captured from half a period before camera 0's first frame of the range to half a
period after its last; a range from a chunk's start or to its end takes every camera's whole, where the chunks were
cut at one time. How far the cameras play apart is `drift`, the recorded capture times of their last
captures gone out, in ms. A clip without headers plays at `fps`.

deep_flow's player decodes color to NV12 (`Player(nv12=True)`), as the camera hands it: half the bytes of BGR
through the pipe, and live's upload path. A chunk's rows are read as text, no process started; a chunk whose files
cannot be read is refused, logged. They are read once and kept for the chunk playing, the one loaded and the last
played, and a row is parsed when its capture is read, so no load holds the interpreter: a chunk of a minute is 3000
rows a track, some 40 ms of parsing at once **(deduction, from the Measured 8.3 ms)**.

### The replay

`TrackReplay` plays one producer's tracks of one camera, pictures and lines alike, from the player's captures: each
item decoded through the producer's codec and handed out at its recorded latency after its capture, no sooner than the
item before it, as it came live. Which tracks make one item the codec says (`item_tracks`); an item's latency is that
of the first of its tracks that holds one. An item without a recorded latency plays at its capture, held only by that
order. Each replay has its own thread, which waits on a `utils.Waker`, so each producer's items go out on their own
thread, as live, and their order across producers is not fixed. A jump drops what waits. A replay knows nothing of
who uses its items: an app wires them where the live producer's go.

| Producer            | Its replay                                    | Goes to                                                                  |
|---------------------|-----------------------------------------------|--------------------------------------------------------------------------|
| the camera          | `replay.Camera.frames`                        | the replay camera's frame callbacks                                      |
| the camera pipeline | `replay.Camera.tracklets`                     | the replay camera's tracklet callbacks, with the players where recorded  |
| the pose stage      | one per camera, made by deep_flow and low_flow | the pose producer (`CameraPerception.submit_poses`), as live's poses    |

A camera fed the clips (`ClipSource`) gets them at their captures, 20 ms apart in a recording of 50 fps, and adds its
own latency.

### The replay camera

`replay.Camera` (`modules/camera/replay`) is a `CameraSource` without a device, a thin wrapper over the camera's two
replays: it plays nothing itself. Its frames go on as the camera delivered them: the mirror as recorded, depth frames
with the recorded alignment and confidence, and, for a chunk not straightened when delivered, the reprojection in the
app's `projection` through its `rotation`: with the app camera's `TiltCorrection`, of the recorded tilt past its
`view_tilt` and the recorded roll on the recorded lens, else of the rotation alone. That matches live's to within
`TILT_STEP` (0.25°): live makes it from the IMU's newest tilt and roll, the recording keeps those read with the frame
**(deduction)**. It takes only the groups its parts write into (the camera's, its sensor's, its IMU's and its
depth's), which it fills as a live camera does, and the app's rotation: its lens comes with the recording.

Its tracklets are the recorded ones, marked `straightened` ([What is recorded](#what-is-recorded)). Of a chunk with
the players track they come with the players the camera held, as recorded, their times moved onto the play's clock
as the frame's: the replay runs nothing of the camera's, so its players start and end where the camera's did. It
makes no data of its own: an app with the PC detector hands its tracker the OC-SORT trackers' tracklets in their
place ([PERCEPTION.md](../perception/PERCEPTION.md#the-perception-stage),
[TRACKER.md](../tracker/TRACKER.md#the-oc-sort-tracker)), another model, timing and GPU load than live.

### The recorded poses and masks

The poses' replay hands each capture's entry on as the camera pipeline's poses message (`CameraPoses`,
[PERCEPTION.md](../perception/PERCEPTION.md#the-cameras-poses)), marked straight, stamped with its capture, the points
put in the frame by their box. deep_flow takes them in a replay, and low_flow with its `device` at `CAMERA`, in place
of the pose model, which is then not made and not loaded. One rule for every track: the app's settings say whose data
is used, and the recording's never mixes with a model's; the PC detector's boxes over the camera's or the recorded
tracklets (low_flow's on `device` `PC`), the PC's poses or the recorded ones (low_flow's `device`).

- A capture recorded without an entry, not posed or its poses lost with its image, sends none; an empty entry is an
  empty message, which ends the tracked player as live; a pose recorded as missing goes on without box and points.
- A recording without the poses track has none, so nobody has a pose, and the player's health names it.
- The masks' replay hands each capture's entry on as the camera pipeline's masks message (`CameraMasks`), marked
  straight, stamped with its capture; low_flow takes them on `device` `CAMERA` for the perception frame join, as
  live. An entry recorded without a mask plays none.
- The segmentation masks' replay hands each capture's entry on as the segmentation's masks (`Masks`), stamped with its
  capture, each mask uploaded to the GPU and written before it goes on, its box back on the image by the recorded
  image size; hd_trio takes them with perception's `replay_masks` on, in place of RVM, which is then not made, and
  cuts no segmentation crop. An entry not run plays as not run, a dropped mask as its player without a mask.
- The poses are by the recorded `track_id`, as are the recorded players. A host tracker's players, on the recorded
  tracklets, have the same ones, as it is the same tracker on the same messages as live **(deduction)**.

## The package's layout

`modules/recording` moves named pictures and lines and imports only `modules/video`, `utils` and `settings`; the
camera and the producers import it. A camera that feeds recorded clips through its device (`oakd.Camera` and
`oak4.Camera` with `clips`) takes them by the camera's `ClipSource` protocol, each a `Capture`. Before a camera's first
capture goes out the player hands it to the info callbacks (`add_info_callback`): what a source sets up from, the
headers' info and the first tilt and roll.

| Folder      | Role                                          | Holds                                                                                          |
|-------------|-----------------------------------------------|------------------------------------------------------------------------------------------------|
| the root    | the tracks, the file's format, writing        | `track`, `capture`, `chunk`, `recording_join`, `recorder`                                      |
| `player`    | playing                                       | `player`, `play_clock`, `chunk_readers`, `frame_hand_over`, `recording_folder`, `track_replay` |

`player` has its tests beside it; `tests` holds the root's tests, the tests through the real encoders
(`test_round_trip`, `test_rig`, `test_mp4`), the converter's, and what the recording tests share (`recordings.py`).

## Measured

| What                                                    | Value                        | On                                              |
|---------------------------------------------------------|------------------------------|-------------------------------------------------|
| tracklets after their frame's capture, live             | about 33 ms **(site fact)**  | P800, oak4, 50 fps                              |
| `video_latency`, median                                 | 29.7 ms                      | `20261112-124918_hands_v2`                      |
| the host, from a frame's arrival to its poses, in -sim  | median 34 ms, p95 65 ms      | the same, pose model on                         |
| parsing a chunk's metadata at once                      | 8.3 ms                       | 597 lines with poses                            |
| a player's poses in the metadata                        | about 400 bytes a frame      | five decimals **(deduction)**                   |
| the detector in -sim                                    | 1 ms a frame on the GPU      | YOLOv8n                                         |
| a step forward, paused, to every camera's next capture  | 4 to 21 ms                   | HDgamma, CPU decode, hd_trio D1 recordings      |
| a step back or a paused seek                            | 155 to 217 ms                | the same: three cameras, color and masks        |

The first rows are of a layout before, where the color's latency was `video_latency` and a chunk's metadata one file.
By `scripts/pose_recording_probe.py` (gone), deep_flow with the PC's pose model, on `20261112-124918_hands_v2` (P800,
one player throughout), 12 s each:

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

FFV1 was the fallback then, exact and on the CPU; an exact picture is now lossless HEVC ([VIDEO.md](../video/VIDEO.md#streams)). The second row is one H.264 picture holding both, which limits depth to 8 bits at a range fixed when recording.

On the real camera, recording: Deep Flow live over USB at 50 fps, `P800` color 992x800, `video_quality` 24, `keyframe_interval` 50, color, depth and confidence encoding at once on the iGPU, 28.4 s each, started 10 s after the first frame, the two back to back on 2026-11-21. Load is the UHD 770's engines in Windows' GPU Engine counters, 17 samples, mean; QSV's encode shows on its 3D engine and VDBOX (VideoDecode):

| Color | 3D engine | VideoDecode | Queues, max                 | Dropped | Frames, 3 streams | Chunk   |
|-------|-----------|-------------|-----------------------------|---------|-------------------|---------|
| H.264 | 29.7 %    | 5.0 %       | writers 1, recorder 2       | 0       | 1418              | 87.1 MB |
| HEVC  | 36.0 %    | 4.1 %       | writers 1, recorder 1       | 0       | 1421              | 72.4 MB |

HEVC adds about 6 points and leaves the 3D engine about 63 % free, so color records in HEVC; the chunk comes out 17 % smaller.
