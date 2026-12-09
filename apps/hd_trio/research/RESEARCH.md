# hd_trio research

The tools that turn hd_trio's research recordings on HDgamma into recordings in today's layout (version 2) and play
them: the converter, the offline pass and HD player. The offline pass and HD player sit in `apps/hd_trio/research/`
as they belong to hd_trio; the converter is the repository's (`scripts/convert_recording.py`), with hd_trio's
version 1 reader in `apps/hd_trio/scripts/version_1.py`.
The scientists' guide to the converted files is [RESEARCH_DATA.md](RESEARCH_DATA.md); open work is in
[HD_TRIO_RESEARCH_PLAN.md](HD_TRIO_RESEARCH_PLAN.md).

The code is written, built and run on HDgamma in `C:\Developer\Poser2_v5` (deep-flow), beside the data **(site fact)**.

## Converting a recording

```
python scripts/convert_recording.py <source>... --output <folder>                 # a recording or a folder of them
python -m apps.hd_trio.research.offline_perception <recording>...                  # poses, tracklets and masks into them
apps\hd_trio\research\build_hd_player.bat [OUTPUT]                                # HD player, work\matthias\hd_player by default
```

A converted recording goes to `C:\Developer\DATA\work\matthias\Movement\<version>\<recording>`, mirroring `raw`.
Everything outside `work\` is read-only, and the video identifies people, so it never leaves HDgamma
(DATA's README, **(site fact)**). The originals are the source of truth: the conversion only reads them and writes new
folders. A run skips recordings already converted.

## The source

**(seen on HDgamma, 2026-12-08)**

- `C:\Developer\DATA\raw\Movement\v0`..`v4`, about 565 recordings, 89 GB. The set converted is v2, v3 and v4 (372
  recordings, about 14.8 GB); v0 and v1 were too experimental. The live app is `C:\Developer\UmUv4` (main).
- Per camera (0, 1, 2) H.264 1072×1072 `<cam>_C_<chunk>.mp4` chunks of 10 s with no frame times; in v4 per chunk a
  `pose_<chunk>.h5` whose entries are not frames (228 against 230) and whose `recording_start` is on the Unix clock.
- The cameras were asked for 23 fps, slightly variable. v3/v4 are tagged 23 (right), v0–v2 30 (wrong). Measured
  roughly: v0 ≈ 22.2, v1 ≈ 24.0, v2 ≈ 23.0, v3/v4 ≈ 23.0.
- The old recorder cut every camera's chunk on one 10 s timer; within a chunk the cameras differ by 0–4 frames, most in
  the first and last chunk.
- The catalog (`DATA\catalog\catalog_generated.csv`) names each visit's movement folder; EEG and audio files carry
  Unix-time stamps, so they can be added to a converted recording later.

## The converter

The version 1 reader writes per camera one `color` `.mp4` joined from its chunks by stream copy: the packet data is
untouched and only the timestamps are rewritten to 23 fps, so the pictures are never encoded again. An `imu` and a
`sensor` track hold an empty row per frame, as a camera that reported nothing records. The color's
header gives the copied H.264's pixel format and fidelity lossy. Each camera keeps all its frames; differing counts go
in the headers' `info` ([RECORDING.md](../../../modules/recording/RECORDING.md#the-tracks)), never refused. The check
compares every packet's data and timestamps in and out (`modules/recording/converter.py`).

The old files hold no capture times, so the converter estimates them: the old recorder cut a chunk every 10 s of real
time, so each camera's frames in a chunk are spread evenly over that chunk's 10 s, and the last chunk, whose length is
unknown, runs at the mean rate of the recording's full chunks. Each frame is kept exactly once. The headers' `info`
names the method, its accuracy (about 0.2 s, worst at the first and last chunk), each chunk's frame count and rate per
camera, the source's fps tag beside the true rate, and the recording's start on the Unix clock: from v4's `.h5` to the
millisecond, else from the folder name to the second, and which of the two (`StartSource`).

## The offline pass

The old poses are not frame-aligned and come from the old pipeline, and the old recordings hold no tracklets or masks,
so `offline_perception.py` makes them anew; the old `.h5` is read only for v4's start time. Shaped like
`scripts/perception_parity.py`, it runs hd_trio's PC stages one after another on one thread for every frame (person
detector, OC-SORT tracker, player selector, crops, RTMPose-L, RVM), with hd_trio's `umu.json` and models, and hands each
frame's results to hd_trio's tracklet, pose and mask codecs. They write the `tracklets`, `players`, `poses`,
`segmentation_masks` and `segmentation_boxes` tracks at that frame's capture; the pass then rewrites the captures and
headers to add its tracks, with the came flag set and the latency empty, as offline compute time is not the live
latency and the player would delay the poses by it. Every frame gets its result and a rerun gives the same results.

The masks use hd_trio's live format: 8-bit gray, one tile per player at the crop size (804×1072 with `umu.json`), in
the recorder's `video_codec` (H.264 for hd_trio) at the encoder's default quality. The poses' and masks'
`TrackHeader.info` names the models and the commit that made them (`provenance.py`). Each recording runs through stages
made anew, so no tracker or segmenter state carries from one recording into the next. The TensorRT engines are built
on HDgamma first (`scripts\makemodels.bat hd_trio`).

## HD player

`hd_player.py`, started with `python -m apps.hd_trio.research.hd_player [recording]` or from its build, plays a
recording through `modules/recording`'s `Player` in one OpenCV window, with no panel and no GL. A `Player` is made for
each opened recording, its `needs` built from the recording's headers, so every track plays. HD player sets the
player's settings from code: pause, step and a seek to a frame number, and the back buffer of up to 10 s but never more
than a quarter of the PC's free memory at start, sized from the first held capture's real bytes
([RECORDING.md](../../../modules/recording/RECORDING.md#playback)). It takes each capture by `add_capture_callback`.

It decodes on the hardware when a decoder works on the PC it runs on (`pick_decoder`), else on the CPU. An iGPU's 8-bit
frames are copied to memory by `hwdownload` (`modules/video/hardware.py`).

The window holds, at the top, an `open` button and one checkbox per track the recording holds, named from its headers;
the three cameras side by side; at the bottom a play/pause button, the timeline the width that is left, and previous
and next frame buttons. OpenCV's Win32 window has no button, checkbox or full-width trackbar, so all of them are drawn
and clicked. An unchecked track is only hidden: it keeps being decoded, so a click shows it at once. Each known track
has its drawing (boxes with their `track_id`, players marked on their box, poses, the mask tinted on the CPU at the
drawn size, the mask boxes); a line track it does not know gets its checkbox and its values as text under its camera.
The keys are in [RESEARCH_DATA.md](RESEARCH_DATA.md#watching-a-recording), one per command, from one table in
`hd_player.py` (`COMMANDS`) that the key handling reads and the help draws; a key not in it does nothing, and the
window's close button quits. The in and out markers are the recording player's (`PlayerSettings.in_out`), with its
`keep_markers` off: HD player neither reads nor writes `in_out.json`. `o` puts the out marker after the frame shown,
as the out marker is exclusive. A bracket dragged shows its frame through the player's `scrub` and sets the marker
when let go, so a drag writes the marker once; let go while playing, playback goes on from the in marker. The last opened recording is kept in
`%LOCALAPPDATA%\HD player\last_recording.txt` (`LastRecording`): HD player has no settings, and its build folder is
replaced at each build. A recording given on the command line counts as opened. At start HD player opens the one on
the command line, else the last opened one; with neither, or when it is gone, the window holds only the `open` button,
and no dialog opens by itself. The `open` dialog is Tk's, as OpenCV has none. It starts in the last opened recording's
parent folder, its version folder; without the file, or when its folder is gone, in its own folder, logged once. Tk's
folder dialog cannot select a folder in it.

### The build

`build_hd_player.bat` makes a one-folder PyInstaller build of HD player, with Python, the packages it imports, ffmpeg
and RESEARCH_DATA.md inside, started with `hd_player.exe` with no repository or venv. It leaves out torch, TensorRT,
depthai and GL (about 150 MB). It is windowed: no console opens, and HD player logs to
`%LOCALAPPDATA%\HD player\hd_player.log`, beside `last_recording.txt`, written anew at each start; ffmpeg starts without
a window (`modules/video/process.py`). A new build replaces the folder; the build's commit shows in the app. The ffmpeg it
carries is the repository's, in `tools\ffmpeg`, copied beside `hd_player.exe`, where Windows finds a program it starts
first; the release and its minimum are in [VIDEO.md](../../../modules/video/VIDEO.md).

## Measured

On HDgamma, v4 recordings.

| What                                   | Measured                                                        |
|----------------------------------------|-----------------------------------------------------------------|
| HD player frame time, paced by capture | 43.3 ms median, every frame within 1 ms of its time             |
| Step forward from the open decoders    | 4–21 ms                                                         |
| Step back by a seek (6 decoders, CPU)  | 155–217 ms                                                      |
| iGPU frame to memory, H.264 1072×1072  | 3.7 ms by ffmpeg's fallback, 1.5 ms by `hwdownload`             |
| iGPU 8-bit pictures against the CPU's  | byte-identical                                                  |
| 12-bit HEVC on HDgamma's iGPU          | not decoded in hardware                                         |

One v4 camera's masks (D1 recording, camera 0, CPU decode), against the masks before at near lossless HEVC:

| Masks           | Size     | Edge error | One-thread decode | Jump of 200 frames |
|-----------------|----------|------------|-------------------|--------------------|
| HEVC QP 10      | 63.6 MB  | reference  | 7.9 s             | 179 ms             |
| HEVC q 30       | 10.4 MB  | 3.0/255    | 4.2 s             | 125 ms             |
| H.264 q 30      | 12.5 MB  | 2.8/255    | 2.8 s             | 89 ms              |

A `-q:v` number is not the same quality in both codecs. At near lossless the masks were 2.3 Mbit/s against 0.4 for the
color, about 80 % of a converted recording.
