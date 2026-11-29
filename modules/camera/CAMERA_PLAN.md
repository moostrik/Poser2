# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by inference, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## J. After the build

- **J1. The IMX378's lens in its 1080 and 4K modes.** Problem: `read_lens_calibration` asks the factory
  intrinsics at the mode's size (`getCameraIntrinsics(socket, 1920, 1072)`), which scales the full sensor's width
  to the frame **(seen)**. The IMX378's 1080 and 4K modes read the middle 3840 of its 4056 columns, so the focal
  the warp takes is about 5 % short: the frame spans about 92° where the open log says 97°, players are about
  5 % larger than `fov` says, and straight lines bow slightly toward the edges **(deduction; no IMX378 was
  attached)**. hd_trio on location runs this mode (umu.json: color, `P1080`, square, `fov` 95; its OAK-1 W units
  are deployed there) **(seen)**; with the nominal lens before, the same error was about 3 %. To do: each sensor
  mode names the part of the sensor it reads, and the intrinsics are asked for that part (the call's crop
  corners), so the focal and center are the mode's own. Checked at hd_trio's first open on location with this
  code: each unit's `lens:` line reads about 92°, and a straight edge stays straight from side to side, which
  also shows whether this lens is equidistant as the White Space ones are (measured on those four only). Rule:
  "Fix a problem where it is made, not where it shows".

## K. Locking the recording's format

The recording's format ([RECORDING.md](../recording/RECORDING.md)) is to be locked: from here on every recording
made keeps playing. What a later change may still add is a field or a track; K1 and K2 make that safe. Scanned
2026-11-29: `modules/recording`, `modules/video`, the two apps' wiring, and the old folders in
`apps/hd_trio/data/test_video` and `apps/white_space/data/recordings`, which are all `<cam>_C_<chunk>.mp4`, hd_trio's
with `pose_<chunk>.h5` beside **(seen)**.

- **K1. The format gets a version number.** Problem: a chunk does not say which layout it is; the reader guesses
  from the fields it finds (`flip_h` for the mirror, no `straightened`, no `tracklets`: `_older_names`,
  `chunk_tracks` in `chunk.py`) **(seen)**. Each later change adds another guess, and a file cannot be told from
  a broken one. To do: the two layouts that stay get a name. Version 1 is the plain clip, a
  `<cam>_C_<chunk>.mp4` with no metadata, every old hd_trio and white_space recording: it holds no number, and
  having no metadata is its mark. Version 2 is today's layout, with `version` 2 in its info line and its tags
  (Matthias, 2026-11-29). A chunk with metadata and no `version` is read by today's older-chunk rules, which
  stay until K4. An added field does not raise the version, a changed meaning does, and a reader refuses a
  version higher than it knows, with a line that says so. Checked by `test_chunk.py`.
- **K2. A reader skips what it does not know.** Problem: `chunk_info` hands every key of the info line to
  `ChunkInfo`, and `_frame` every reading to `FrameReadings`; one key they do not know raises, and
  `parse_metadata` then returns no info and no frames, so the chunk plays as an untimed color clip without its
  tracklets and poses **(seen)**. So a field added after the lock makes new recordings unreadable for a checkout
  from before it (the site PC, an analysis script). To do: the known fields are read, an unknown one is named once
  in the log. Checked by `test_chunk.py`: an info line and a frame line with an extra key read back whole.
- **K3. The depth's unit is in the file.** Problem: the depth track holds millimeters in 3 mm steps, a constant in
  the code (`DEPTH_STEP_MM`, `depth_frame.py`) that the file does not hold **(seen)**; a change of that constant
  makes every depth recorded before it play at the wrong distance. To do: `depth_step_mm` in the info line, the
  reader takes the file's, and a chunk without it reads 3. Checked by `test_round_trip.py`. deep_flow's only.
- **K4. The test recordings are converted to version 2, and the reader keeps two versions.** Problem: beside
  versions 1 and 2 the reader carries the rules of two layouts of the refactor's weeks: the chunks
  with `flip_h`, `rotate90` and `flip_v` (`_older_names`), and the chunks without `straightened`, `tracklets` and
  `poses`, whose tracklets a replay straightens again (`ChunkInfo.straightened` None, `chunk_tracks`) **(seen)**.
  Only our own test recordings are of them **(deduction; their tags are not read yet)**, and a locked format
  that keeps them keeps two more ways to read a file for good. To do, right after K1 to K3, so the
  locked reader never carries them (Matthias, 2026-11-29):
  - Converted are the deep_flow and low_flow recordings Matthias recorded himself, no probes (Matthias,
    2026-11-29): `20261112-124918_hands`, `20261112-125832_measure`, `20261112-130012_edges` and
    `20261112-130105_show`, in `apps/deep_flow/data/recordings` and `apps/low_flow/data/recordings` **(seen)**.
    And deep_flow's `20261121-010616_measure_confidence` and `20261124-102304_Test`, the two that hold the
    depth's confidence (Matthias, 2026-11-29).
    Every other recording of those weeks plays as version 1 afterwards, its video only. First their tags are
    read with ffprobe, to see which layout each is of.
  - A converter, `scripts/convert_recording.py`, writes a recording as version 2 into a new folder beside it,
    without encoding anything: an `.mp4` chunk's clip is copied as it is and its `.jsonl` written anew; an
    `.mkv` chunk's streams are copied (ffmpeg `-c copy`, as `merge_chunk` does) with the new metadata attached
    and the new tags. Lossless (Matthias, 2026-11-29). It writes what the recording plays today: a chunk that
    does not say it holds tracklets or poses plays none **(seen: `chunk_tracks`)** and is written so. The two
    old layouts' reading rules move from `chunk.py` into it, their only user from then on.
  - The converter compares each converted chunk with its source: the same streams, frames and metadata lines.
    One converted recording per app is checked by a `-sim` start. The converted folders take the old ones'
    place in the settings files, the documents and the scripts that name them; the old folders stay on disk
    until Matthias removes them.
  - Then the reader refuses a chunk with metadata and no `version`, with a line that names the converter; it
    plays nothing of it. RECORDING.md's lines on older chunks go to the converter's docstring.
    Checked by `test_chunk.py`, and a test of the converter on one small chunk of each old layout.

  After it the reader knows version 1 and version 2.
- **K5. An old clip plays at its own frame rate.** Problem: a clip without its `.jsonl`, every old hd_trio and
  white_space recording, is paced at the app's `fps` setting (`Decoding.fps`, `PlayClock`), not at the rate its
  `.mp4` stores **(seen)**; where the two differ the recording plays too fast or too slow **(deduction; the old
  clips' rates are not read yet)**. To do, first: the rates of one old folder of each app read with ffprobe; when
  they are the apps' `fps`, this step goes. Else: `PlayClock` paces a camera without times at its clip's own
  rate, which the folder's probe reads already (`StreamInfo.fps`), and the playhead's seconds take the same
  rate (`Player` divides by `fps` today). Checked by `player/tests/test_play_clock.py`.
- **K6. A test holds each version.** Problem: that a folder of color `.mp4` clips without metadata plays (found,
  color only, frames as stored, no mirror, no reprojection) is read in the code **(seen)** and held by no test
  (`test_mp4.py`, `player/tests`) **(seen)**, so a later change breaks every old hd_trio and white_space recording
  unnoticed. To do: that test in `test_mp4.py`, and one for a version 2 chunk kept as a file in `tests`, which a
  later version must still read.
- **K7. The documents say what is locked.** Problem: RECORDING.md describes the layout without naming it as the
  kept one, and HD_TRIO.md's Recordings says the recorder runs with `mirrored` on and that the recordings hold no
  tracklets, where `Recorder` takes `straightened` and hd_trio's `main.py` asks for tracklets and poses
  **(seen)**. To do: RECORDING.md names versions 1 and 2 and says every later version keeps reading them; HD_TRIO.md's
  section follows the code.
- **K8. hd_trio's pose `.h5` and its video are one recording, cut at one time.** Three problems, all in how the
  session's two recorders (`Recorder`, `PoseRecorder`) share start, stop and split and each do the rest alone:
  - The folder. `PoseRecorder._on_start` names and makes its folder at once, in the start's own call; `Recorder`
    names its folder a moment later on its own thread, and `make_folder_name` adds a counter when that folder is
    there already **(seen)**. So with both on (umu.json), the `.h5` files land in `<time>_<name>` and the video in
    `<time>_<name>-2` **(deduction from the code, not run)**; every old recording has them in one folder **(seen)**.
  - The cut. The video is cut after the newest capture handed in when the split fires (`_on_split`, `_cut`); the
    poses are cut where the split lands in the pose recorder's queue **(seen)**. Poses come about a pose latency
    after their capture, so the poses of a video chunk's last frame or two are at the start of the next `.h5`
    **(deduction)**. Who notices: an analysis that reads `pose_003.h5` beside `0_C_003.mp4`.
  - The times. An `.h5` entry's time is when it reached the pose recorder **(seen: `submit_frames`)**. An entry
    is the poses of one set, hd_trio's three cameras, each pose with its own camera's capture time
    (`Frame.timestamp`) **(seen: `PosePipeline`, `pose_arrays`)**, which the file does not keep.

  To do, the first of it a test in `apps/hd_trio/tests` that shows the two folders today. What the video
  recorder does right is taken over: time comes from the data, and a cut is a capture time (Matthias, 2026-11-29):
  - `PoseRecorder`'s core is written anew around three methods: `start(folder)`, `cut(timestamp)` and `stop()`.
    An entry goes by its poses' capture time: a `cut` ends the chunk with the entries captured up to its time,
    and the rest open the next. `frame_io.py`, the file's layout, stays.
  - One mechanism, two callers. Its start, stop and split buttons call the methods: its own folder, and a cut
    after the newest capture it has seen, the video recorder's own rule (the intro's recorder, the session's
    with the video off; pose-only recordings are in use **(seen: folders with only `.h5`)**). In hd_trio's
    session the video recorder calls them through three output channels wired in `main.py`: its folder at
    start, each cut's capture time once it has made the cut, and its stop.
  - Who calls: the session's pose recorder's buttons act only when the video recorder is switched off at that
    press, as both hear the same start **(seen)**; the caller that started a recording cuts and stops it. A
    video recorder that fails to start records no poses either, and says why as today.
  - A cut is told when it is made, not when it is asked: the video recorder drops a cut still waiting at a stop
    **(seen: `_stop_recording`)**. The pose recorder holds a chunk's entries until it is written **(seen)** and
    divides them by the cut's time.
  - The `.h5` gains each pose's capture time, a dataset per track beside `present`; `timestamps` and the rest
    stay, so every reader of the old layout reads the new files **(seen: `read_chunk` reads by name)**. The pose
    `Player` reads as today.
  - An entry is in the chunk before a cut when its newest capture time is not after the cut. The cameras run
    unsynced, so at a cut one camera's pose of an entry can belong to the video chunk on the other side, at
    most one frame **(deduction)**; its capture time in the file says which.

  Checked by tests in `modules/pose/tests` (a cut by capture time with late entries; alone and called), the
  hd_trio test (one folder; an entry captured before a cut is in the chunk before it) and one hd_trio recording
  by hand. This is HD_TRIO_PLAN.md A1's last part, which goes there when this is built.

Not steps, as they are: the container's own frame times are even at `fps` and the real capture times are in the
metadata (raw frames piped to ffmpeg carry no time) **(seen)**; an `.mp4` chunk being written when the PC crashes
is lost, at most `split_seconds` of it **(deduction)**.

## Open

- deep_flow's motion smoothing to be retuned by eye: since the view takes the frame's own lens (0b55b0ae) its x/y
  metres are about 1.66x larger live, and the 1€ smoothing opens on the larger of the x/y and z speeds, so its
  `z.rest_speed` and `z.halving_speed` sit differently against the x/y motion (Flow Fluid3D, 2026-11-28)
  **(deduction)**. The view's metres themselves are exact **(seen: checked level and at 30° tilt)**.
- deep_flow's view metres against a measured distance: not checked. The view takes the field of the picture it
  shows, which the IMU's tilt correction fits to the frame: 108.7° live on 2026-11-28 and 82.2° on the
  20261112-125832_measure replay, where the lens gives 79.4° and the settings said 80 **(seen)**; the live camera
  then reads about 30° from level **(deduction from the fitted picture)**.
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
- A grey OAK4's device warp does not start on RVC4, so it delivers no frames (OAK4 Pro W, depthai 3.12.2:
  "Unsupported interpolation type: -1" without an interpolation, "WRAP: Assert (hWarp != NULL)" with BILINEAR)
  **(seen)**; no app runs one. E6 waits for it: a grey OAK4 with depth drops every depth frame, as `DepthFrames`
  takes the lens only from an NV12 frame **(seen)**; the depth is to be aligned to the grey frame from its own
  intrinsics (Matthias, 2026-11-27), checked by an OAK4 probe in grey with depth: depth frames arrive,
  `dropped_depth` stays 0. The grey OAK4's Straighten (its `warp` group, `oak4.Camera(warp=...)`) and its factory
  lens (the IMX586's `fx` as the equidistant focal, checked by its open log **(deduction)**) are built but not run
  on a device.
- white_space's seams with each unit's own lens, compared by eye with the shared lens before (Matthias). Unit F124's
  lens reaches 61.3° left of its center, so at `fov` 127 its left edge near the horizon is about 22.5 px black
  (open log, 2026-11-27) **(seen)**; whether that shows at its seam, and whether `fov` or the overlap answers it,
  is open.

- A camera whose device stores no lens (Vimba, webcam) hands on its frames without one **(seen)**; smile needs
  only their picture. When an app needs geometry from such a camera, its lens is typed once in that camera's own
  settings, from the lens's datasheet or a calibration, and travels with the frame as an OAK's does.

## Rules it touches

- A stage hands on its items in capture order
- A stage that drops an item hands on its result as missing
- A stage that drops an item shows the count to the user
- Inside a package, code that does the same is written once
- Fix a problem where it is made, not where it shows
- Keep settings files in sync with code changes
- Remove obsolete pathways instead of leaving parallel legacy ones
- Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change
- Name a concept by its textbook word, and use that one word everywhere the concept appears
- Similar things share the noun and differ by a qualifier
- Update all affected call sites in the same change
- The same setting has the same name on every camera
- A setting that several cameras have is written once
- A camera's pipeline holds only the stages its settings ask for
- A camera refuses a sensor mode its sensor does not have
- A camera is agnostic of the stages before and after it
- A thread's loop catches an exception per item, logs it and goes on with the next
- Log exceptions with context; never fail silently
- Clean up in an explicit stop or teardown, never in `__del__`
- A thread that waits for a moment waits on a `utils.Waker`
- Settings connect the user and a component, not two components
- Downstream of the camera, take time from the frame or the tick instead of reading a clock
- Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from
  settings
- A package is one thing, and its name is that thing
- Its `__init__.py` holds what other packages use
- Its files each hold one class or one subject, named after it
- Its tests sit in its `tests/` folder
- A docstring says what the thing is
- Keep `Field` descriptions to one short line of panel text: what the value is and its unit
- Mark anything not verified in code
- A document describes what is built; what is not built is in the plan
- Stamp a frame or tracklet message once, where the backend hands it over, with its moment of capture where the
  device reports one, else its arrival
- `oak_device/` holds only code that reads the same on depthai 2 and depthai 3
- The OAK-D gets no new stage on its device
- The parts of one capture carry one stamp
- Add tests where they give long-term leverage, not ceremony
- A script sits in a `scripts/` folder: the repo's, or its app's when only that app uses it
