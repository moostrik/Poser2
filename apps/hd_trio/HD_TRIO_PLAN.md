# hd_trio's plan

What is next for hd_trio, the app in [HD_TRIO.md](HD_TRIO.md): bring it in line with deep-flow's refactored modules,
step by step, module by module, then install it on location. **(seen)** marks what was read in the code (deep-flow at
cdd06cc4b), **(deduction)** what is inferred.

`main` is the hd_trio running at the museum, the working version; deep-flow is the target. Each pipeline is rebuilt
in turn: camera and perception, flow and render, pose. low_flow is the example. The three OAK-D cameras, one player
each, one fluid per screen, the sequencer's states, the intro figure, the Art-Net bars, the OSC to Max and the `.h5` pose
recordings (kept readable) stay what they are. The OAK-D keeps its reprojection (rotation, mirror, warp, not
cylindrical). It need not look as it does today. Each topic moves its own settings into the tab of main's section
that builds it, in the data's order (camera, perception, pose, flow, sequencer, render, inout), and updates the documents it
makes stale.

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
| tabs (built) | the setup files load without warnings; owed: the app started on `umu.json` and on `studio.json`, the session's card with its video, pose and osc cards in the sequencer's tab (Matthias) |
| colors (built) | the settings files load without warnings; owed: the apps started, by eye (Matthias): each pose monitor's lines in its own color, hd_trio's three players in the flow card's colors on the screens and the monitors, hd_trio's lines in the player's color with `player_color`, white_space's poses in their players' colors |
| masks (B) | `modules/video`'s gray and 12-bit round trips with 0 and 255 (0 and 4095) back unchanged; ffprobe: `color_range=pc` on every gray track of the new recording and of the two retagged ones, which play in ours as before; the codec's tests and its quality round trip; -sim recording a session: the first frames of the recording keep their color, the recorder drops no capture (the encoder budget, its drop count), each camera's masks file plays in any player as the player's gray silhouette in its crop; that recording on -sim with `replay_masks` on: the mask on `VIEW_0`/`VIEW_1` and the silhouette on the screens as when it was recorded, RVM greyed on the perception tab and not in the perception light (Matthias); an old recording on -sim with `replay_masks` off as today |

## B. hd_trio records its masks

hd_trio's mask is RVM's, one per camera (one player a camera): an alpha matte, float16 0–1 on the GPU at the
segmentation's crop size (`segmentation.crop_size`: 540 × 720 at `studio.json`'s `P720`, 810 × 1080 at `umu.json`'s
`P1080` **(deduction)**), with the box its crop was cut at, by track id, in perception's `Masks` result, handed on
written; the render reads only its `mask` and `box` (`ViewMask.place`) **(seen)**. The depth's confidence is recorded as
its own picture track, 8-bit gray, lossy (`PixelFormat.GRAY`, `Fidelity.LOSSY`), declared by its producer's codec
(`CameraTrackCodec`) **(seen)**.

1. **Gray tracks in full range.** Problem: a gray picture track (`PixelFormat.GRAY`, `GRAY12`: the depth, its
   confidence, low_flow's masks, and B3's) uses its codes' full range, 0–255 (0–4095), but its `.mp4` is tagged video
   (TV) range, as `picture_encode` sets no range **(seen)**; a reader outside ours (ffmpeg's default gray conversion, a
   scientist's tool) squeezes it to 16–235 and reads it wrong (the video thread's finding). Our own reader asks ffmpeg
   for the stored format (`nv12`, `p012le`, `decode_pix_fmt`), so it converts nothing and reads right **(seen)**. To do:
   in `modules/video/stream/picture_format.py`, `picture_encode`, for `GRAY` and `GRAY12` only, color unchanged, the
   stream tagged full range by its bitstream filter, `-bsf:v hevc_metadata=video_full_range_flag=1`, as B2 retags:
   it changes the tag and no pixel, where `-color_range pc` on the raw input, which has no range, could have ffmpeg
   scale the codes **(deduction)**. Every gray track is HEVC **(seen: depth `GRAY12`, confidence and masks `GRAY`, all
   `LOSSY`)**. Checked by `modules/video`'s gray and 12-bit round-trip tests, with 0 and 255 (0 and 4095) back
   unchanged, and ffprobe showing `color_range=pc` on a gray track. A recording made before keeps its tag and reads as
   before in ours **(deduction)**. Docs: VIDEO.md's picture formats, where a gray picture's range is stated (gray
   tracks full range, tagged so), RECORDING.md linking to it, and `PixelFormat`'s docstring.
2. **Today's converted recordings retagged.** Problem: the recordings converted today carry the video-range tag on
   their gray tracks (their files **seen**, the tag **(deduction)** from `picture_encode`):
   `deep_flow/.../20261203-114356_DeepMeasurement_v2` (`depth`, `confidence`, two chunks) and
   `low_flow/.../20261207-002218_LowMes_v2` (`masks`); `hd_trio`'s `intro_2_v2` and smile's `Oak Test_v2` hold only
   color, and need nothing. To do: each gray `.mp4` retagged by stream copy, no
   re-encode (`-c copy -bsf:v hevc_metadata=video_full_range_flag=1`), written beside it and swapped in once ffprobe
   shows `pc` and our reader plays it as before, the original kept until then.
3. **The codec.** Problem: no codec holds RVM's mask. low_flow's `MasksTrackCodec` does not fit **(seen)**: it holds
   the camera's hard labels, each pixel a player's slot over the frame, as gray levels read back to the nearest slot; an
   alpha would come back as two levels, and its box would be lost. To do: a codec of perception's `Masks`, one camera's
   result an item, in `modules/perception/segmentation/` beside the segmenter that makes it, as the pose model's
   `PoseTrackCodec` sits in `pose/` (RECORDING.md: a producer's tracks are in its own package; `modules/camera` holds
   the camera's own). Two tracks that follow the capture:
   - The picture, as the confidence is: 8-bit gray (alpha × 255), lossy, a fixed row of tiles at the crop size, as
     many as one camera holds players (the codec's constructor; one in hd_trio, whose player selector holds one a
     camera **(seen)**, so one crop: 540 × 720 or 810 × 1080), side by side in the line's row order, a missing
     player's tile zero; its size and the tile size in its info.
   - The line, a row per player, in its tile's order: its slot, its `track_id` and its box, in pixels of the straight
     image at the size the crop was cut from, the columns and the info naming that space, so the file reads without
     our code.

   Every masks message encodes the whole picture, nobody's included (all zero): a picture track without a picture
   yet drops the whole capture, its color included (`Recorder._picture` raises) **(seen)**. Nobody: no rows; not run
   (`masks` None): the line marked as not come, as the recorder records a track that did not come. A player whose mask
   was dropped: its row, its tile zero. So a replay answers every image as the segmenter does. The quality is a
   constant of its own beside `DEPTH_QUALITY` (`MASK_QUALITY`), picked from a round trip of one recorded mask at two or
   three `-q:v` values, by the edge's error. The mask comes to the CPU in the codec's encode, on the recorder's
   thread; it was handed on written, and is marked on the stream that reads it (`record_stream`), as `ViewMask` does.
4. **hd_trio declares it.** Problem: hd_trio's recorder takes the color, the tracklets and the poses (`main.py`'s
   `codecs`) **(seen)**. To do: the codec beside the others in `main.py`; `_on_masks` hands each camera's `Masks`, the
   ones it gives the join, to the video recorder too; its headers in `played`, so the player reads them. Three more
   gray encodes beside the three colors: the encoder budget is measured in A's recording run, by its drop count.
5. **The replay plays the masks.** Problem: `-sim` runs RVM again on the recorded video **(seen)**, so a replay
   shows another mask than the screens had. To do: an INIT setting in hd_trio's perception group, the tab that
   builds the segmenter, `replay_masks`, on by default, in `umu.json` and `studio.json`; it acts with
   `camera.replay`. On: a `TrackReplay` of the codec per camera (`'Masks'`, as low_flow's) hands each capture's
   recorded masks, each tile at its box, to the perception frame join in the segmenter's place, the masks uploaded to
   the GPU and finished before they go on; the segmenter is not handed the crop step's sets, its group is greyed (`set_inactive`)
   and its meters are out of the perception light. Off: RVM as today, for a recording without masks (all before B),
   whose join would otherwise wait for masks that never come, hold `KEPT` frames, then show none **(deduction)**. Pose,
   detector and tracker run again as today; the crop step cuts no segmentation crop and the join takes no `Crops`,
   which nothing in hd_trio or the render reads **(seen)**. A recording replayed and recorded again records the masks
   it played, as low_flow's.
6. **Docs.** HD_TRIO.md's Recordings: what a recording holds (the masks) and what `-sim` plays; RECORDING.md's track
   table (the two tracks, the producer perception's segmentation, the tile row, the box's space, the quality) and "The
   recorded poses and masks" (hd_trio's masks' replay); PERCEPTION.md: RVM's masks recorded, and its line "A recording
   holds no masks, so a replay has none", stale since low_flow's masks are recorded **(seen)**; CAMERA.md unchanged.
7. **Tests.** In `modules/perception/segmentation/tests/`: the codec's headers and info; a round trip of the tile row
   (within the lossy step), slots, track ids and boxes in pixels; nobody, not run and a dropped mask; a picture for
   every message, nobody's included; the recorder writing the line of a result not run as not come, which "not run"
   rests on (`Recorder`'s write, "every line track that has a sample") **(deduction)**; the item's capture time on
   the play's clock. hd_trio's tests and pyright; the check row in A.

### B's names to settle

- The codec `SegmentationMasksTrackCodec`, its tracks `segmentation_masks` and `segmentation_boxes`, qualified by
  their producer beside the camera's `MasksTrackCodec`; the setting `replay_masks`.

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

- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`)
- Rely on running the real-time system for integration: A, the on-location camera test
- An item that leaves its package is finished, its GPU work included: B5, the replayed mask uploaded before it goes on
- A model answers every image it is handed, None where it did not run: B3, B5, the replay in the segmenter's place
- Its tests sit in its `tests/` folder: B1, B7
- A tensor read on another stream than the one that made it is marked there (`record_stream`): B3's encode
