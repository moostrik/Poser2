# hd_trio's plan

What is next for hd_trio, the app in [HD_TRIO.md](HD_TRIO.md): bring it in line with deep-flow's refactored modules,
step by step, module by module, then install it on location. **(seen)** marks what was read in the code (deep-flow at
cdd06cc4b), **(deduction)** what is inferred.

`main` is the hd_trio running at the museum, the working version; deep-flow is the target. Each pipeline is rebuilt
in turn: camera and perception, flow and render, pose. low_flow is the example. The three OAK-D cameras, one player
each, one fluid per screen, the sequencer's states, the intro figure, the Art-Net bars and the OSC to Max stay what they
are; old `.h5` pose recordings are read only by the research converter (h5py), and hd_trio writes none after topic B
(his card 2026-12-09). The OAK-D keeps its reprojection (rotation, mirror, warp, not cylindrical). It need not look
as it does today. Each topic moves its own settings into the tab of main's section that builds it, in the data's order
(camera, perception, pose, flow, sequencer, render, inout), and updates the documents it makes stale.

## A. Checks

| Step | Check |
|------|-------|
| each | hd_trio's tests and pyright; the app started |
| perception (built) | owed: 30 against 60 fps: intro_1 is recorded at 23 fps, so two short studio recordings, three players (Matthias), one at 30 and one at 60, each played back with the same model rates and read for the render's rate, the GPU time per frame and the drops per model; the rate that holds the render at 60 goes in the studio file, umu's measured on its machine at the on-location camera test. By eye (Matthias): the figure and the mask aligned on the screens |
| flow and render (built) | owed: -sim, the fluid on the three screens, each fading with its own player; each stage's monitors in the viewports; rough look only |
| view and color (built) | owed: the flow tab's fluid card without a LUT, the final picture through `flow.lut` as before, low_flow's through its new `flow.lut`, `FINAL` after the fluid's monitors in hd_trio's lists; the background color behind the monitors, windows 1–3 black (Matthias); -sim, the pose monitor on the centered view, on the player while the window turns, and low_flow's as before; the mask on `VIEW_0`/`VIEW_1` as RVM's, on the player; no black rim on the silhouette on the screens and on `SILHOUETTE`; the colorized player as before, its edge on the player's outline, on `COLOR_0`/`COLOR_1`; the centering and the silhouette as before; `VIEW_0`/`VIEW_1` show the view; `COLOR_0`/`COLOR_1` show the colorized player and the track color; `VIEW_POSE`, `SILHOUETTE` show the final picture's layers; each player's fluid in its flat track color, as today; the foreground's settings in the flow tab's color card, the silhouette's and the center pose's in the render tab; the colorized player's blend, now once per capture, by eye |
| recording | one new hd_trio recording through the rebuilt app at the studio, three players; it becomes the -sim default |
| pose (built) | owed: the similarity follower (750 ms to start) and the interpolator on each tick's time (`step` MEASURED) by eye; the new estimator by eye (Matthias): jitter at rest, `rest_speed`, `max_horizon`; what is seen goes to the pose thread, which tunes it. Then the fluid's look tuned for real |
| the settings' fields (built) | owed: the app started, its log without READWRITE warnings; a sequencer run to its end ends the session's recording |
| intro (built) | owed: -sim through WHITE_POSE to ENJOY_IN: the figure on every screen, from the in to the out marker once, against the old one by eye (Matthias); the rebuilt `20261208-005437_intro_2` copied to umu's PC by hand |
| centering (built) | owed: -sim: the view still while the player stands still, upright, no jitter in its position, scale and rotation, and the window follows a step at once, by eye (Matthias) |
| view per frame (built) | -sim measured: the motion 30 captures/s of 30 on the cameras with a player; owed: -sim by eye (Matthias): the view steady, the center pose's lines on the player, the intro's window on LERP |
| density fade (built) | -sim: `fade_time_used` follows each screen's motion, 4 to 18 s; owed: the fluid card by eye (Matthias): `fade_time_still`, `fade_time_moving`, `fade_time_used`, no `density.fade_time` |
| tabs (built) | the setup files load without warnings; owed: the app started on `umu.json` and on `studio.json`, the session's card with its video and osc cards in the sequencer's tab (Matthias) |
| colors (built) | the settings files load without warnings; owed: the apps started, by eye (Matthias): each pose monitor's lines in its own color, hd_trio's three players in the flow card's colors on the screens and the monitors, hd_trio's lines in the player's color with `player_color`, white_space's poses in their players' colors |
| masks (built) | `modules/video`'s gray and 12-bit round trips: 0 and 255 (0 and 4095) back, the streams tagged full range; the codec's tests; its quality measured on a synthetic mask (RECORDING.md); owed: -sim recording a session (Matthias): ffprobe `color_range=pc` on its gray tracks, the first frames keep their color, the recorder drops no capture (the encoder budget, its drop count), each camera's `segmentation_masks` plays in any player as the player's gray silhouette in its crop; that recording on -sim with `replay_masks` on: the mask on `VIEW_0`/`VIEW_1` and the silhouette on the screens as when it was recorded, RVM greyed on the perception tab and not in the perception light; an old recording on -sim with `replay_masks` off as today |

## B. Chunks

Recordings are cut into chunks (10 s, white_space's show 60 s) only because the old recorder did so; hd_trio already
records one file per track from start to stop. Chunking stops in every app, white_space's show included (his word
2026-12-09): the recorder, the .h5 pose recorder (removed whole), hd_trio and white_space. The file layout stays version
2: a file keeps its chunk index in its name (always `000` now), so the player still plays old chunked recordings and no
recording is converted.

1. **The apps' chunk settings.** Problem: hd_trio still carries a chunks card that does nothing
   (`_ChunkedRecorderSettings.chunks`, `split_seconds` 10 in `studio.json` and `umu.json`, hidden `SessionGroup.split`
   with `Session._on_split` calling `split_chunk`); white_space hands `ChunkSettings` to its recorder (`split_seconds`
   60 in `public.json`, 10 in `studio.json`) **(seen)**. Fix: both apps' recorders take plain `RecorderSettings`; the
   chunk groups, split buttons and preset `chunks` entries go; `apps/hd_trio/tests/test_session_recorders.py`'s recorder
   (`chunks=self.session.video.chunks`) and its cut test, white_space's `SessionGroup` docstring ("which splits its
   chunks"), HD_TRIO.md and white_space's docs follow. Check: hd_trio and white_space tests; both apps start with a
   clean log; no chunk field in their panels.
2. **The .h5 pose recorder.** Problem: hd_trio records its poses twice: in the recording's pose track (`PoseTrackCodec`,
   written as it goes) and through `PoseRecorder` to .h5 (`session.pose`, stage RAW, BBox + Points2D), which holds every
   entry in memory until a cut or stop, at most 50,000 (`MAX_ENTRIES`, about 36 min at 23 fps; past that poses are
   dropped) and loses all on a crash **(seen)**. Fix (his card and word 2026-12-09): hd_trio drops `PoseRecorder`:
   `main.py`'s pose recorder and its frames callbacks, `connect_recorders` and the `pose_recorder` parameter of
   `Session`, `_StagePoseRecorderSettings` and `SessionGroup.pose`, the presets' `pose` entries,
   `test_session_recorders.py`'s pose part, HD_TRIO.md. `modules/pose/recorder/` goes whole (`PoseRecorder`,
   `PoseRecorderSettings`, `Player`, `frame_io`'s `write_chunk` and `read_chunk`), with its exports from
   `modules/pose/__init__.py`, `modules/pose/tests/test_frame_io.py` and `test_pose_recorder.py`, POSE.md's recorder row
   and section and RECORDING.md's line about it (the pose thread took its recorder topic out of POSE_PLAN.md). Old .h5
   files are read only by the research converter, which uses h5py directly (`convert_recording.py` `recording_start`)
   and keeps working; h5py stays a dependency for it. Check: hd_trio tests; pose tests; guard tests (imports); hd_trio
   -sim records with no .h5 and its pose track holds the poses.
3. **The recorder's chunking.** Problem: `modules/recording`'s `Recorder` carries a whole split machinery
   (`ChunkSettings` with `split` and `split_seconds`, the `chunks` argument, `split_chunk`, the split wait `SPLIT_WAIT`
   with held captures, `_split_camera`, the timer, `add_cut_callback`) that after steps 1 and 2 no app uses **(seen)**.
   Fix: it goes; a recording is one chunk from start to stop; `add_start_callback` and `add_stop_callback` stay. The
   player is not changed (it still plays a folder of chunks in order, which white_space's version 1 show clips and the
   research originals are, and RECORDING.md keeps saying so). The player's chunked-folder tests (`test_player.py`,
   `test_rig.py`, `test_round_trip.py`) keep their coverage: a helper in `modules/recording/tests/recordings.py` writes
   chunk `000` and `001` directly, without the recorder's split. A recording is finished only at stop, by one stream
   copy of each picture track's whole temp file into a plain .mp4: a long recording's stop copies all of it and the disk
   needs room for two copies meanwhile; RECORDING.md says so. RECORDING.md and the module docstring follow. Check:
   recording and player tests (the recorder's own split tests go); the research converter's tests; an hd_trio and a
   white_space -sim record + replay; one -sim recording of about 10 minutes, its stop-to-finished time and temp disk use
   read and written in RECORDING.md.

Each step removes the last callers of what the next one removes, so the repository works after each.

## On location (later)

The refactored app goes to the site PC, which runs the old hd_trio until these pass (Matthias, 2026-12-06).

- **The camera test.** Problem: hd_trio's cameras on location (OAK-1 W, IMX378 at `P1080`) have not run the
  refactored camera code; its lens intrinsics are asked for the full sensor width while the mode reads the middle
  3840 of 4056 columns, so the focal is about 5 % short **(deduction)**; the fix is the camera plan's (its Open,
  [CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). To do at the first open: each unit's `lens:` line reads
  about 92°, a straight edge stays straight from side to side, the frame rate and drops per camera on the pinned bar
  hold over a sequencer run, and a live recording with `mirrored` on (a live frame comes with `flip_h` on, which a -sim clip
  does not) plays back by hand with its poses on the figure.
- **The security and system audit.** Problem: the site PC runs unattended for weeks and has not been checked
  since the old app was installed **(site fact)**. To do, written down per item in HD_TRIO.md's install section:
  Windows and driver updates held as smile's rig is (README, "New PC"); what starts at login; automatic login and
  the account it uses; remote access in use, its accounts and passwords; the firewall's open ports, only what the
  installation needs (OSC to Max, Art-Net) on its network; the antivirus's exclusions; power and sleep settings; the
  clock's time source; disk space and where the logs and recordings grow; the installed Poser2 commit and venv.

## The rules it touches

- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`; B also
  white_space's `public.json`, `studio.json`)
- Rely on running the real-time system for integration: A, the on-location camera test
- Remove obsolete pathways instead of leaving parallel legacy ones: B
