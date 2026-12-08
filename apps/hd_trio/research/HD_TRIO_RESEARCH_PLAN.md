# hd_trio research recordings: plan

Goal: the hd_trio research recordings on HDgamma become recordings in today's layout (version 2), and a viewer plays the three cameras with their poses and masks in sync. The scientists watch them in the viewer and read the same files in their own tools (Python, R, Excel). The code is written and committed on iAAi (deep-flow); after his push, `C:\Developer\Poser2_v5` on HDgamma pulls it, and everything runs there, beside the data. EEG and audio are not part of this plan, but the converted recording carries what they need to be added later.

**(seen)** marks what was read on HDgamma or in the code, **(deduction)** what is inferred.

## What is there (seen, 2026-12-08)

- Source: `C:\Developer\DATA\raw\Movement\v0`..`v4`, about 565 recordings, 89 GB. v4 = 202 recordings, 8.1 GB, 2026-08-15 to 2026-12-06, the current hd_trio. The live app is `C:\Developer\UmUv4` (main), left untouched.
- Each recording: per camera (0, 1, 2) H.264 1072×1072 `<cam>_C_<chunk>.mp4` chunks of 10 s, no frame times; in v4 per chunk a `pose_<chunk>.h5` (COCO-17 points, box, scores, one stamp per entry when it reached the recorder; entries are not frames: 228 against 230; `recording_start` on the Unix clock). One v4 recording has no .h5, one only empty ones.
- Frame rate: asked 23 from the cameras, slightly variable. v3/v4 tagged 23 (right); v0–v2 tagged 30 (wrong). Measured roughly: v0 ≈ 22.2, v1 ≈ 24.0, v2 ≈ 23.0, v3/v4 ≈ 23.0.
- The old recorder cut every camera's chunk on one 10 s timer; within a chunk the cameras differ by 0–4 frames, most in the first and last chunk. It kept no capture times.
- hd_trio's PC perception runs as threads joined by callbacks, paced by the cameras (`apps/hd_trio/main.py`); `scripts/perception_parity.py` runs the same PC stages one after another on one thread over a recording.
- The catalog (`DATA\catalog\catalog_generated.csv`) names each visit's movement folder; EEG and audio files carry Unix-time stamps.

## Decided (Matthias, 2026-12-08)

- The scientists watch in a viewer and read the files themselves; the viewer runs on HDgamma, beside the data; a new viewer, HD player, not hd_trio replaying; HD player, the converter and the offline pass live in `apps/hd_trio/research/`, as they belong to hd_trio.
- The originals are the source of truth: the conversion only reads them and writes new folders; they are replaced only when Matthias is completely happy.
- Non-destructive: pictures are copied bit for bit, never encoded again.
- Poses, tracklets and masks are made anew from the video by hd_trio's own PC perception, in an offline pass over every frame; the old pose values are not kept. The old `.h5` is read only for v4's start time.
- Honest data: we have the data we have and know how it was made; make the best of it and say what is estimated.
- One file per track for the whole recording, no chunks.
- EEG and audio later, easy to add.
- The set: Movement v2, v3 and v4 (372 recordings, about 14.8 GB); v0 and v1 were too experimental.
- Output: `C:\Developer\DATA\work\matthias\` (DATA's README: everything outside `work\` is read-only; video identifies people and never leaves HDgamma; DATA's `.gitignore` keeps `work\` out of git).

## A. Video and timing

1. **Convert the video.** Problem: the old chunks are 10 s H.264 clips, some tagged at a wrong rate, with no frame times, which no current player or outside tool reads as one synced recording. Fix: a converter, `apps/hd_trio/research/convert_recording.py`, writes, per recording, a new folder in today's layout: per camera one `color` `.mp4` joined from its chunks by stream copy, its timestamps rewritten to 23 fps (packet data untouched), a captures file with a row per frame (A3's times), and the headers. Nothing is refused for differing counts: each camera keeps all its frames, and the counts go in `info` (A2). The color track's header gives the copied H.264's real pixel format and fidelity lossy; nothing in the readers needs a change (Video and Camera, seen at 5fed46a1c). RECORDING.md's "HEVC tagged `hvc1`" becomes "H.264 (`avc1`) or HEVC (`hvc1`)", as the recorder already writes H.264 for a picture only looked at.
2. **A place for facts about the whole recording.** Problem: the headers json holds only version, fps and the tracks, so facts about the whole recording (A3's timing) have no home. Fix: one optional top-level `info` dict beside `version` and `fps` (an added field: the version stays 2), in `modules/recording`, with a round-trip test and its line in RECORDING.md. Facts about one track go in its `TrackHeader.info`, which exists.
3. **Honest timing.** Problem: the old files hold no capture times, so a player or a scientist cannot tell when a frame was taken, and EEG cannot be lined up later. Fix: the old recorder cut a chunk every 10 s of real time, so each camera's frames in a chunk are spread evenly over that chunk's 10 s (the last chunk, whose real length is unknown, at the mean rate of the recording's full chunks); those are the captures' times, and the player plays them like any recording's. Each frame is kept exactly once, never copied to fill a gap. The headers' `info` names the method, its accuracy (about 0.2 s, worst at the first and last chunk), each chunk's frame count and rate per camera, the source file's fps tag beside the true rate (v2 said 30), and the recording's start on the Unix clock (from v4's `.h5` to the millisecond, else from the folder name to the second, and which of the two).

## B. Poses and masks

1. **The offline pass.** Problem: the old poses are not frame-aligned and come from the old pipeline, and the old recordings hold no tracklets or masks; hd_trio's own perception is paced by live cameras and can drop. Fix: `apps/hd_trio/research/offline_perception.py`, shaped like `perception_parity.py`, runs hd_trio's PC stages one after another on one thread for each frame of each converted recording (person detector, OC-SORT tracker, player selector, crops, RTMPose-L, RVM), with hd_trio's location settings file (`umu.json`) and models, and hands each frame's results to hd_trio's tracklet, pose and mask codecs, which write the `tracklets`, `players`, `poses` and mask tracks into the recording at that frame's capture; it then rewrites the recording's captures and headers files to add its tracks (came flag per capture, latency left empty: offline compute time is not the live latency, and the player would delay the poses by it). Every frame gets its result, a rerun gives the same results, and it runs faster than real time. The masks use hd_trio's live format (HD Trio, 174df2c7/6956bc1d/fad536bf): `SegmentationMasksTrackCodec` writes the `segmentation_masks` picture track (8-bit gray, lossy HEVC, full range, one tile per player at the crop size, 804×1072 with `umu.json`) and the `segmentation_boxes` line track (each tile's crop box in pixels). The poses' and masks' `TrackHeader.info` names the models and the commit that made them. First the TensorRT engines are built on HDgamma (`scripts\makemodels.bat hd_trio`, a few minutes, no download).

## C. HD player and guide

1. **HD player.** Problem: the scientists have no way to watch the three cameras with their poses and masks together. Fix: HD player, in `apps/hd_trio/research/hd_player.py` (not an app the launcher lists; started with `python -m apps.hd_trio.research.hd_player`), on the recording player (`modules/recording` imports only numpy, psutil, OpenCV and our settings, utils and video, and decodes through ffmpeg), in one OpenCV window, no panel and no GL: the three videos side by side, each camera's poses and mask drawn on it by OpenCV, pause, frame step, seek, a time and frame readout, and a recording opened through a folder dialog (Tk, in Python's standard library; OpenCV has none) or given on the command line.
2. **A guide for the scientists.** Problem: they need to read the files without us. Fix: a short document beside the data: the folder layout, each CSV's columns and units, how frames and times match, the estimated timing and its limits, reading with pandas; it points to `DATA\MOVEMENT_SIMILARITY.md` for how each version computed the similarity.
3. **HD player without the repository.** Problem: the scientists cannot run an app from a Poser2 checkout and its venv. Fix: a build script makes a one-folder build of HD player (PyInstaller) with Python, its packages and ffmpeg inside, into `C:\Developer\DATA\work\matthias\hd_player\`, started with one double-click; HD player imports only what it plays and draws, so no TensorRT, depthai, GL or panel goes in (about 150 MB). A new build replaces the folder; its version and commit show in the app.

## D. Run

1. **A few first.** Problem: what the scientists need from the files and the viewer is not known yet; converting all of them before that risks doing it twice. Fix: A and B run on a few recordings, one each from v2, v3 and v4 (the v4 one with poses in its `.h5`), into `C:\Developer\DATA\work\matthias\Movement\<version>\<recording>`, mirroring `raw` (candidates, status ok in the catalog: v2 UMU251227-1415, v3 UMU260428-1230, v4 UMU261206-1420; the scientists' own picks go first); the scientists watch them in the viewer and read the files with the guide, and their feedback comes back into this plan.
2. **Convert the set.** Problem: the rest are still in the old layout. Fix: after their feedback and Matthias's word, A and B run over all of v2, v3 and v4 (about 15 GB again), then counts are checked against the originals. New v4 recordings arrive until about 14 December, so a run skips recordings already converted and runs once more after that date.

## E. Chunks

1. **hd_trio records without chunks.** Problem: hd_trio's new recordings are still cut into 10 s chunks, which we no longer want. Fix: hd_trio hands its recorder no chunk settings (`chunks=None` in `apps/hd_trio/main.py`), so the video and the pose `.h5` are one file per recording; its test of the 10 s default goes; HD_TRIO.md's line on chunks follows.
2. **Afterwards.** Ask HD Trio and Video and Camera to remove chunking from the recorder and hd_trio's pose recorder.

## Checks

| Step | Check |
|------|-------|
| A | per recording: frames per camera equal in and out, packet data identical; `info` round-trip test; the recording's tests |
| B | one recording by eye in HD player: poses and masks on the players; a second run: same frame counts, tracklets and poses equal within a small tolerance |
| C1 | HD player opens, plays, seeks and steps on three recordings (Matthias) |
| C3 | the build starts from `work\matthias\hd_player` on HDgamma with no venv active and plays a recording |
| D1 | the scientists' feedback, written into this plan |
| D2 | totals per version against the originals; originals unchanged |
| E1 | hd_trio's tests; one short hd_trio recording is one chunk |
