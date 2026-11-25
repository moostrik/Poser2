# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`,
the capture match) is read by every app and by inference, recording, tracker and render. The backends are each one
kind of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow
and smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. Detection in every app, live and in playback

Matthias, 2026-11-25. Today one flag means two things: `camera.yolo` (INIT) builds the OAK-D's own detector live and
the PC detector in replay, so the two can't be set apart, and the PC detector exists only in replay
(`white_space/main.py:82-92`, `hd_trio/main.py:86-94`) **(seen)**. `person_detector.enabled` defaults to True and no
settings file saves it; with it off the model is still loaded and warmed up (`person_detector.py:34`, `:59-65`)
**(seen)**. deep_flow and low_flow read `person_detector.enabled` too (low_flow's settings file saves it off)
**(seen)**.

The word is "track", the container's and the player's term (as MP4 and Matroska): what a recording holds and the
player plays, images, depth, confidence, tracklets and poses. Tracklets and poses are timed metadata tracks
(Matthias, 2026-11-25).

The design, each module agnostic and the app combining them:
- Playback shows the tracks the app expects (deep_flow images and depth, white_space images and tracklets, and so on,
  declared by the app), in a track widget. Tracks the recording holds but the app doesn't expect are not shown.
  Which tracks the recording holds is read when it opens and never saved, so a track switched on plays whenever the
  recording holds it (Matthias, 2026-11-25).
- Each inference step has its own `enabled`, on by default for the steps the app needs.
- The PC detector's `enabled` is INIT: fixed at start, a restart to switch. Off, its model is not built or loaded;
  the recorder's expectation and the tracker's source stay fixed for the run (Matthias, 2026-11-25).
- Live, the OAK's own YOLO is the source's boxes, as the recorded tracklets are in playback, so live and playback
  follow the same rule **(deduction)**.
- Both on: the recorded or device tracklets still arrive and go unused, at next to no cost **(deduction)**. Both off:
  no boxes and no players, a valid choice, no warning.
- The cost is GPU time per image per camera (not measured live).

- A1. The term: "track" everywhere, code, descriptions and documents. `ChunkStream` becomes a track type,
  `video_frame_types` (`PlayerSettings`, `RecorderSettings`) the tracks, and `expect_parts` becomes
  `expect_tracks`, with their uses. One line in `.claude/rules/glossary.md` under "Modules and apps": "- A timed
  sequence of one kind of data in a recording: a "track"; not `stream`, `frame type`".
- A2. Each app declares the tracks it expects, next to its player settings; the player reports the tracks a
  recording holds, read from its chunks' info lines when it opens, with no scan. `ChunkInfo` gains `tracklets` and
  `poses` beside `depth` and `confidence` (read in `ChunkReaders`) **(seen)**. The recorder writes the info line at a
  chunk's first frame (`Recorder._write_metadata`) **(seen)** and sets them there from the tracks it takes
  (`expect_tracks`), as a container declares its tracks at its start: a chunk recorded with poses has a poses track,
  however many poses came. A frame none came for holds None (`FrameMetadata.tracklets`, `.poses`), a drop **(seen)**.
  A folder holds a track when one of its chunks does; a chunk without it plays nothing for that track. Older chunks
  have no entry, so their tracklet and pose tracks show greyed; an older `.mp4` chunk holds color only **(seen)**.
- A3. The track selection: `PlayerSettings.tracks: Field[list[Track]]` with `Widget.checklist` (as
  `PanoramaCompositorSettings.parts`), saved in the settings file, all expected tracks on by default. `Checklist`
  gets a per-item disabled state, an item greyed and unclickable on its own (today it greys only as a whole,
  `SortableList._rebuild`) **(seen)**, taken from a READ field of the recording's tracks (as `Player.folder` takes
  its options from `available_folders`). The player plays only the selected tracks. It replaces
  `PlayerSettings.video_frame_types` and `recorded_poses.enabled` (`RecordedPoses`, `_on_asked` in deep_flow and
  low_flow). The settings files of all four apps follow.
- A4. The PC detector (YOLO with SORT) has its own `enabled` (INIT), off by default in white_space and hd_trio; the
  app builds it whenever it is on, live and in playback, and does not build or load the model when it is off. The
  settings files of all four apps follow.
- A5. One rule per track: when the model that makes a track's data is on, its data is used. The PC detector's boxes
  over the camera's own or the recorded tracklets, kept as `_host_detecting` is today, now also live; the pose
  model's poses over the recorded ones (`RecordedPoses`).
- A6. `camera.yolo` means only the camera's own detector, and its description says so: `OakCameraSettings.yolo`,
  and white_space's and hd_trio's `camera.yolo` shared to every camera through `_cam_share`;
  `person_detector.enabled`'s description and its settings class's docstring lose "the replay backend's stand-in"
  and say what it is: the PC detector, live and in playback. The settings files follow.
- A7. The recorder: `expect_parts(tracklets=…)` (by then the track's name) is true when the camera's detector or the
  PC detector is on, so live with the PC detector on it records the PC detector's tracklets (today it expects the
  device's, `white_space/main.py:124-126`) **(seen)**.
- A8. deep_flow and low_flow follow the same design (both read `person_detector.enabled`); their camera's own
  detector is `cam_0.model_chain` (`deep_flow/main.py:74`) **(seen)**, as `camera.yolo` is the OAK-D's.

Check: a settings test for the track field (save and load of a list of enums); a recording test that writes a chunk
with tracklets and poses and one without, and reads both back; a -sim run per app (deep_flow, low_flow, white_space,
hd_trio); a short live white_space run with the OAK-Ds and a short live deep_flow run with the OAK4, each with the PC
detector on and its GPU time.

## Open

- The OAK4 is to run standalone, as an OAK App **(site fact)**. Depth alignment then needs a home: `ImageAlign` is
  the only alignment on the camera and fattens near objects ([Depth](oak4/OAK4.md#depth)), and its firmware cannot be
  changed. The options are to keep sending raw depth with its `DepthAlignment` to a PC that runs `DepthAlign`, or to
  run the same reprojection as a host node on the camera's CPU, whose speed for 144,000 points a frame has not been
  measured. A Script node is too slow for it **(deduction)**. Nothing to do until the OAK App is planned; its first
  step then is that measurement.
- Feeding the OAK4 a recording, when an OAK4 app needs it; no OAK4 app is fed one, and depth is not fed back
  (Matthias, 2026-11-23 and 2026-11-24). One input node, its queue from `createInputQueue()`, as the frames source in
  place of `add_camera`'s (OAK4.md, The backend); `oak4.Camera(settings, cam_id, clips: ClipSource | None = None)`
  as the OAK-D's camera with clips, with no Neural Depth, no sensor controls and no IMU; the fed frame stamped with
  its recorded capture, as the OAK-D's. The Player is built with `nv12=True` in the OAK4 apps **(seen)**, so a clip
  frame needs no conversion, only its strides and planes. First a probe with the OAK4 attached, on Matthias's go: the
  crops and their keypoints land in the frame (an `ImgTransformation` made from the recorded lens and size, through
  `FrameCropper` and `remapPointTo`), a stamp set on the host frame comes back through `capture_time`, and 720p NV12
  sent at 60 fps holds the rate **(deduction, not run)**. deep_flow and low_flow's -sim plays its recording through
  `replay.Camera`, which hands on what the recording holds.
- Upside-down camera. The warp treats `flip_v` as a pure mirror of the delivered frame, and the panoramic tracker
  turns a flipped camera's boxes over with `flip_v_roi` before reading rows (tracker B12, 208def79) **(seen)**. If
  `flip_v` is ever used for a camera mounted upside down, the warp's tilt (the OAK-D's `clip_warp_mesh` negates tilt
  and `lens_center_y` for `flip_v`) and the tracker's row model need a look **(deduction, untested; all cameras run
  `flip_v` off)**. The OAK4 flips by `flip_v` in its warp mesh (`add_warp`, tilt 0.0) and, for a color camera, on
  the host (`flip_v_on_host`) **(seen)**. Nothing to do until a camera is mounted upside down.

## Rules it touches

- A stage of the data pipeline has its own thread
- A stage inside it has its own thread only when it blocks or would hold up the others
- A stage hands on its items in capture order
- A stage that drops an item hands on its result as missing
- A stage treats a missing value the same whatever its cause
- Only the tracker ends a player
- A stage that drops an item shows the count to the user
- A stage that only needs the latest value, like the render, reads it at its own tick
- Inside a package, code that does the same is written once
- Fix a problem where it is made, not where it shows
- Prefer composition over inheritance for runtime assembly
- Keep settings files in sync with code changes
- Remove obsolete pathways instead of leaving parallel legacy ones
- Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change
- `.claude/rules/pose-processing.md`, "across the crossing and an async step the latest record is held": stale, the
  async step went in D3; for the rules thread
