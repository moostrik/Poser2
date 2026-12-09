# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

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

## A. Recording

1. **Recording's leftovers.** Problem: `Player.held` and `recording_folder.py` `FolderProbe.headers` are read only by
   tests and RECORDING.md "Playback", left from the track comparison that moved to `TrackReplay`; `recorder.py`
   `_latency` is never called, `_encode` works it out inline; four lines say what the code no longer does: the
   `player.py` `_on_folder_changed` comment ("the probe decodes whole clips"), `PlayerSettings.health` ("Green while
   the recording plays": it is green while a folder is open without a fault), RECORDING.md "ends the player as live"
   (a tracked player, not the `Player`) and the `scripts/convert_recording.py` docstring **(seen)**. Do: remove `held`
   and `headers` with their asserts (`test_player`, `test_in_out`, `test_chunk`, `test_mp4`, `test_round_trip`,
   hd_trio's `test_version_1`) and the doc's lines; `_encode` calls `_latency`; correct the four lines.
2. **The player's loop as one handler per message.** Problem: `player.py` `Player.run` is a ~130-line chain of
   `if message.kind == …` over 10 states and 9 message kinds, so what one message does in one state is found only by
   reading the whole chain **(seen)**. Do: the state machine's two halves apart: `_handle(state, message)` is a
   `match message.kind` calling one method per kind (`_handle_start`, `_handle_stop`, `_handle_scrub`, …; the
   `_on_<name>` names are the settings callbacks', on the panel's thread), each with its own guard, giving the next
   state; `_advance(state)` runs one method per state with work, named as `_update_scrub` is (`_update_load`,
   `_update_loading`, `_update_playing`, …), in today's order within one pass, since one pass can cross states (LOAD
   to LOADING); the auto-start moves to its own method, and `run` is the pass: one message, `_skip_unplayable`,
   `_advance`, `_retire` (every pass, whatever the state, a load after it while playing), `_clean`, the readouts, the
   stop check and the wait. What each pass does is unchanged. `State` and `MessageType` become `IntEnum`, and
   `recorder.py` `RecState` too.

Check, each step: `modules/recording` unit tests and pyright; 2 also a short -sim start.

Rules it touches: "Remove obsolete pathways instead of leaving parallel legacy ones"; "Inside a package, prefer
writing code that does the same once"; "Prefer `IntEnum` for an enum".

## B. Video

1. **One H.264 encode.** Problem: the H.264 arguments are built three times: `encoder.py` `encoder_works`,
   `clip_writer.py` `h264_encode` and `apps/smile/save/share.py` `make_share` (from `H264_OPTIONS`); a change in one
   misses smile's share clip **(seen)**. Do: `h264_encode` and `master_encode` move into `encoder.py`, `encoder_works`
   and `share.py` call `h264_encode` (its quality options as an argument), `H264_OPTIONS` leaves `__init__`;
   `master_encode`'s `_MASTER_PIX_FMT` moves with it and `encoder.py` imports `ClipInput` from `clip_writer.py`,
   which then imports nothing of `encoder.py`; `encoder.py`'s docstring says it holds the clip encodes (H.264 on
   each chip, the HEVC master) and their trial; VIDEO.md's encodes paragraph names `encoder.py` as their place;
   `screen_recorder.py` and `test_clip_hevc` import `master_encode` from its new place; `pick_encoder`'s "ffmpeg or
   ffprobe not on the PATH" log says what failed now that `tools\ffmpeg` is tried first. Check also: a test that
   `make_share`'s ffmpeg arguments are unchanged (it has none).
2. **StreamReader hands over the frame only.** Problem: `StreamReader` carries `frame_type: object` (the track's name)
   and `chunk_id` only to give them back; its one caller, `chunk_readers.py` `_load`, wraps the callback in a lambda and
   casts the name back to `str` **(seen)**. Do: the callback is `(frame, frame_id)` and `load` loses `chunk_id`;
   `cam_id` stays for the `FrameSchedule`; `chunk_readers.py`, `apps/deep_flow/scripts/view_check.py`, the scripts
   `depth_align_check`, `gpu_input_timing`, `oak4_probe` and `seek_check`, `recording/tests/recordings.py`,
   `video/tests/test_stream_reader.py` and `video/tests/test_stream_writer.py` follow.
3. **VIDEO.md matches the code.** Problem: the readouts table lists a `dropped` field that does not exist (drops go
   to the 'Screen recorder frames' `DropWarning`); "Every video file is written by `ClipWriter`" is false (smile's
   share clip, the converter's `copy_picture`); the audio sentence sits in the encoder-trial paragraph; four
   docstrings say "stream" for a recording's track (`stream_reader.py`, `stream/__init__.py`, `stream_writer.py`
   `split`/`_record`), and so does VIDEO.md's own text **(seen)**. A track is the recording's: a picture track is one
   mp4, whose video stream a `StreamWriter` writes and a `StreamReader` reads; a line track is CSV. Do: correct the
   table and the sentence, give audio its own place; video's docstrings and VIDEO.md say "video stream" where they
   mean the file's stream and "track" only where a recording's track is meant; recording's code and RECORDING.md say
   "a picture track's `StreamReader`". No renames.
4. **The screen recorder's settings.** Problem: `ScreenRecorderFrameSettings.main_window`, `fill` and `snap` are read
   only by render's `ScreenRecordingCompositor`; the group `quality` is a bag: `chroma` and `bit_depth` are the
   frame's format (`ScreenFormat` is width, height, chroma, bit depth), `frame_step` is copied at `_begin` when
   recording into RAM starts, `max_duration` is the RAM estimate beside `record.duration` and `ram_reserve`; and
   its name is `take.quality`'s, the encoder's CQ **(seen)**. Do: a compositor settings class in render
   (`ScreenRecordingCompositorSettings`) holds the three fields and the recorder's `ScreenRecorderSettings` group,
   handed whole to `ScreenRecordingCompositor`, which hands the recorder its group (`deep_flow_render.py`,
   `low_flow_render.py`), one panel group under the key `render.screen_recording` (`main_window`, `fill`, `snap`
   and the `recorder` group), in place of `render.recorder`; render's `__init__` exports the class; deep_flow's and
   low_flow's `settings.py` (the group) and `main.py` (what they hand the render) follow; `quality` goes: `chroma`
   and `bit_depth` join `frame`, which then is the `ScreenFormat`, and `frame_step` and `max_duration` join
   `record`; `_format_wanted`, `_begin` and `_estimate` read the new places; `ScreenRecorderState` becomes
   `IntEnum`; the settings files `deep_flow` `settings.json`, `low_flow` `settings.json` and `wave_test.json` (the
   key and the groups), VIDEO.md's settings table and its "Length" text, SCREEN_RECORDING.md, `test_screen_recorder`
   and `test_screen_recording_compositor` follow.

Check, each step: `modules/video` and `modules/recording` unit tests and pyright; 4 also `modules/render`'s unit
tests and a short -sim start of deep_flow and low_flow.

Rules it touches: "Inside a package, prefer writing code that does the same once"; "Prefer one settings class for a
component's own settings"; "Prefer `IntEnum` for an enum"; glossary: a recording's "track", not `stream`, `frame type`.

## C. Camera

1. **A takeover reads no display field.** Problem: when auto is switched off, the shown `_used` value is copied into
   the user's setting, in `Oak4ExposureControl` and `OakExposureControl` `_on_auto_exposure_switch`, `ColorControl`
   `_on_auto_balance_switch` and Vimba `SensorControl._take_over`, where the shown value is also rounded **(seen)**.
   Do: each control keeps its last read-back value, set on the device's thread as one tuple in one assignment (so
   the settings thread's takeover needs no lock), and copies that; the two OAK exposure controls stay separate
   classes.
2. **`oak_device/` holds only shared code.** Problem: `straighten.py`, `warp_settings.py` and `calibration.py`
   `read_lens_calibration`/`lens_report` are used only by `oakd`, while CAMERA.md calls `oak_device` "the code both
   OAKs share" **(seen)**. Do: move them into `oakd/`; correct CAMERA.md's `oak_device` table and the
   `oak_device/__init__` docstring; apps import `WarpSettings` from `modules.camera.oakd` already.
3. **One frame size.** Problem: the NV12-aware picture size (`shape[0]*2//3`) is worked out in `replay/camera.py`
   `_emit_frame`, `frame.py` `straight_image`, `track_codec.py` `CameraTrackCodec.info` and perception's
   `image_upload.py` `frame_size` **(seen)**. Do: one `CameraFrame.size`, used by all four; `image_upload.frame_size`
   goes.
4. **Tilt and roll as one pair.** Problem: `TiltCorrection.tilt` and `.roll` are set one by one on the IMU's or the
   replay's thread and read as a pair on the app's tick, so a tick can judge a mixed pair **(deduction)**. Do: one
   tuple `TiltCorrection.reading` (tilt, roll), set in one assignment, as `ImuReadout.measured` is: in `update`, the
   NaN pair and the new pair, and `moved_a_step` reads its roll; its readers follow: `oak4/camera.py`
   `_check_mount`, `replay/camera.py` `update` and `test_tilt_correction`.
5. **Form.** Problem: `tracklet.py` holds the tracklets, `CameraCrop`, `CameraPose(s)` and `CameraMasks`; `FrameType`
   and `TrackingStatus` are `Enum`; `__init__` exports `player_row`, `mask_slot_row`, `tracklet_row`, `slot_levels`
   and `level_slots`, which no other package uses, and `tracklet.py` defines `TrackletCallback`, which nothing uses
   **(seen)**. Do: crops and poses to `pose.py`, masks to `masks.py`, with `camera_players.py`, `source.py` and
   `track_codec.py` importing from them; both enums `IntEnum` (recorded by name, no recording changes), after a grep
   for log lines and keys that format a `FrameType` or `TrackingStatus` (an `IntEnum` formats as its number); the
   five exports go and `test_track_codec` and `replay/tests/test_camera` import them from
   `modules.camera.track_codec`; `camera_row` stays, `scripts/oak4_probe.py` uses it.

Check, each step: `modules/camera` unit tests (`oakd` in `.venv-oakd`), perception's for 3, and pyright; 1 also a
camera start of one OAK4 app and one OAK-D app, on the user's go.

Rules it touches: "A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it";
"`oak_device/` holds only code that reads the same on depthai 2 and depthai 3"; "Inside a package, prefer writing
code that does the same once"; "Its files each hold one class or one subject, named after it"; "Prefer `IntEnum` for
an enum".

## D. Every track the apps record is recorded and played back in a test

1. **A round trip per codec and per picture track.** Problem: HEVC color, which deep_flow and low_flow record
   (their settings files' `video_codec` **(seen)**), low_flow's `masks` track and hd_trio's `segmentation_masks` track
   are never recorded by the `Recorder` and played back by the `Player` in a test, and the recorder is tested on the
   iGPU encoder only **(seen, `modules/recording/tests/recordings.py` `record`)**; a fault there shows only in an app
   run. Do: add a `hardware` argument to `recordings.py` `record()` and `recorder()`; run `RoundTripTest`'s round
   trip as subtests over (H.264, HEVC) x (iGPU, CPU) in place of `HevcChunkTest`, which goes, each subtest gated on
   its own encoder (the class's `IGPU_RECORDS` gate would skip the CPU cases too), the HEVC subtests asserting the
   `hvc1` tag; add a masks round trip and a segmentation-masks round trip over the same subtests (`video_codec`
   applies to the masks' lossy 8-bit gray: low_flow's are HEVC **(seen)**; the latter skipped without CUDA, as the
   segmentation tests are), comparing slots, boxes and rows exactly and the pixel levels within the codec's tolerance.
   Assumes the bundled ffmpeg has libx265 (the gyan full build; the 12-bit CPU `StreamWriter` test uses it
   **(seen)**). Check: modules/recording and the perception codecs' unit tests.

Rules it touches: "Rely on running the real-time system for integration; unit-test infrastructure (settings,
frame/features, serialization, utility primitives, geometry)".

## Recording format changes, collected

Changes that rename or reshape what a recording holds are gathered here and made at once, with one conversion of the
recordings on disk (Matthias, 2026-12-09).
