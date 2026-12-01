# Utils plan

Proposed by the readouts thread, 2026-11-30 (deep-flow at f25aa60e); go 2026-11-30. **(seen)** is read in the code,
**(deduction)** is inferred. The topic spans the apps, but its tools, `FPS`, the latency record and `DropWarning`, are
utils'.

## A. Readouts: rates, pinned bar, drops

Known break left out: hd_trio's pose takes the render rate by binding `windows.avg_fps` (`main.py:199`), against
"Settings connect the user and a component, not two components"; it goes with hd_trio's rebuild.

## C. Drops in one place, the cameras' monitor

Written 2026-12-01 at 97286852. Decided with Matthias: no drop fields on the components; a pinned row `Drops`, its
totals counted from the start of the run; the verdict in the `Camera` badge, its three verdicts (`mount`, `camera_fps`,
`video_rate`) beside it, and the numbers in each camera's readings; one latency chip per camera; playback fills the
camera's readings group; pinned values stay in their groups too; one name, `dropped`, for a drop count that stays.

The survey's counts, 113 fields and 12 groups with nothing else, are not counted again here.

CAMERA_PLAN topic A is built (da7e2a03..6a3fde14): the tracker's settings are `enter` and `stay`, the flow apps'
inference settings sit at `setup.inference`, the render's `camera` stage is `input`. C4 empties groups in that layout; no step
here names a tracker setting.

- **C1. The tally counts per stage, when the drop happens.** Problem **(seen: `drop_warning.py`)**: the tally has one
  total, over 10 s; it takes a drop when its owner calls `warn`, on its next item, so the last drops of a stage that
  stopped never count; and it is stamped with the caller's clock, for some a capture time, read against
  `perf_counter`. To do:
  - `DropWarning(stage, reason='')`: the tally counts by stage; the reason is only in the log line. Today's names that
    hold both are split, each under the name of the stage it belongs to: "Pose: players past the largest batch" is
    `PoseEstimator`, "Crop: players past max_players" `CropExtractor`, "SerialUploader depth without a confidence"
    `SerialUploader`, "Recorded poses: cam 0 ..." `Recorded poses`, "Vimba camera incomplete frames" `Vimba camera`.
  - `add` puts the count in the tally at once, stamped with `perf_counter`; `warn` only logs, as today.
  - `counts(now)`: per stage, the drops of the last 10 s and since the start of the run, of the stages that dropped. Two
    warnings of one stage are one entry. `recent(now)` is the sum of the 10 s. Old entries are let go in `add` too.
  - `total`, this warning's drops since the start, in place of `Stage.dropped`'s own count.
  - A test sets the time through `DropWarning`'s `clock` argument (default `perf_counter`; `Stage` does not pass its
    own), and empties the per-process tally between tests with `DropWarning.clear()`.

  Check: unit tests: two stages, 10 s and total, an entry that ages out of the 10 s and stays in the total, a drop that
  is never warned of, one stage with two reasons.
- **C2. Every dropping place reports to the tally.** Problem **(seen)**: some drops reach no tally, some only through
  another component. To do:
  - The uploaders' tracklet messages before a frame (`_early`, both uploaders), counted in `dropped` only, are added.
  - The cameras' drops reach it through `CameraHealth`, so smile's OAK4, which has none, reports nothing, and
    `dropped_poses` is not in its list. The backends report them themselves, where they count them: OAK4 tracklets,
    crops, poses, depth and clips, OAK-D clips; stage `Camera <id>`, the what as reason. `SlotJoin` and `DepthMatch`
    hand on the increase, not the total; their callbacks warn at each arrival. `CameraHealth` loses `DROP_READINGS`
    and `_warn_drops`.
  - smile's `ClipSaver` logs a full queue once, uncounted; white_space's `TrackerJournal` counts and logs at its end.
    Both add to the tally at each drop.

  The CAMERA producer's own crop settings (`as_cut`, not on the panel) already warn through `CropExtractor`; with C3
  the row shows them.

  Check: a unit test per place: one drop there is one drop under its stage (OAK4's in `test_drop_readings`,
  `test_clip_input`, `test_slot_join`; `.venv-oakd` for the OAK-D).
- **C3. The pinned row `Drops`.** Problem **(seen)**: the panel shows one number, so which stage dropped is only in
  the log. To do:
  - `Pinned.DROPS`, the third row: "Drops", folded until it is opened, its state under `DROPS_KEY` as Latency's.
  - The tree is fixed once described, so a chip per stage cannot be a field per stage. `PanelSettings` gets three
    `READ` list fields, not visible: the stages (`pinned=DROPS`), the 10 s counts and the totals, the last two `joined`
    to it. The link thread writes them from `DropWarning.counts` beside `dropped`; `ValueDiff` sends them in one
    batch. The mirror already carries lists of `str` and `int`.
  - A list field's default cannot be empty **(seen: `field.py`)**, so the three start as `[""]` and `[0]`; the link
    thread writes them before it sends the first values, or a chip without a name shows.
  - A control, `DropsReadout`, beside `PinnedReadout`: bound to the three, it clears and refills its row when one
    changes, as the sortable and the switch list do **(seen: `controls.py`, `_rebuild`)**. A chip is "PoseEstimator 3/12", red only while
    the first number, the 10 s count, is above 0; no chips is "none". The three are set one after the other, so it
    waits for lists of equal length; the last write of the batch shows it right **(deduction)**. `page.py` builds the
    row with it.
  - Chain order: apps make the board and the recorders before the cameras **(seen: each `main.py`)**, so the order
    the warnings are made in is not the chain's. Each app gives `PanelServer` its stages in chain order, from the
    first to the last; a stage matches by its start (`Camera`), what is not in the list comes last.
  - The main row's `Drops` badge stays: the total of the last 10 s.

  Check: unit tests of the row: order, "none", a stage that never dropped has no chip, red and back, unequal lists; the
  fold is remembered. A link test with empty lists through the mirror (`test_link`). A test per app that every stage
  name it makes is in its order list, the names read from the source of the packages it imports (the first argument
  of `DropWarning`, `Stage` and the `ModelWorker`s).
- **C4. The drop fields go.** Problem **(seen)**: each component has its own `dropped` or `dropped_*` beside the
  tally, each with code that copies the count. To do:
  - Fields out: `ModelWorker`s' (detectors, pose, segmentation), `Inference`, both uploaders, `CameraSync`, the crop and
    pose joins, the inference frame join, `dropped_players` (crop, pose), the pose pipeline, Vimba's and the player's
    `dropped_frames`, the recorder's, the screen recorder's, and the readings' five (`dropped_tracklets`, `_crops`,
    `_poses`, `_depth`, `_clips`). With them `on_dropped`, `_count_dropped`, `ModelWorker`'s `_Dropped`, the own counts
    nobody reads, and the board's `get_dropped_inference_frames`.
  - A settings class that held nothing else goes with its group and its constructor argument: `BatchUploaderSettings`,
    `CameraCropJoinSettings`, `CameraPoseJoinSettings`, `InferenceSettings` where an app uses it bare; `CameraSyncSettings`
    keeps its `fps`, with no visible field.
  - The screen recorder's count per take stays inside it: it is in the file's comment and the log line, as `dropped`.
    The recorder's count per recording and the player's per play go: no reader but the panel is left.
  - Tests and scripts that read a field read the warning's total or the tally (`cadence_probe`, `oak4_probe` with its
    reads of the readings' fields, `pose_recording_probe`, `white_space_probe`; the tests of the readings' five in
    `camera/oak4`, `camera/oakd` and `camera`).

  Check: the tests of the packages it touches; no `dropped` or `dropped_*` field but `PanelSettings.dropped`; every
  app's settings files load with no unknown key (deep_flow's and low_flow's `test_settings_files`; the others' in a
  test of their own).
- **C5. `CameraHealth` keeps the badge, its verdicts and its log line.** Built after C6, which makes the class it pins
  in. Problem **(seen)**: it copies seven numbers out of the readings (`video_fps_avg`, `video_low_fps`,
  `video_latency`, `video_latency_p99`, `depth_latency`, `depth_latency_p99`, `link`), so each is on the panel twice
  and the copy is of the worst camera without saying which. To do:
  - The seven go; `camera`, `mount`, `camera_fps` and `video_rate` stay; `update` judges from the readings. deep_flow's
    own `_CameraHealthSettings`, which only pins `depth_latency`, goes.
  - The Latency row's `Video` and `Depth` are one chip per camera, average / 99th percentile from each camera's
    readings. They are pinned in the rig camera's classes only, `RigCameraReadings` (`Video`) and `DepthReadings`
    (`Depth`, deep_flow's alone), each p99 `joined`; smile's `oak4` and `replay` groups are not pinned (`Group`'s
    `pinned=False`).
  - The panel control adds the camera id, from the `cam_<id>` group, to the label where the app has more than one
    camera: "Video 0 12/18 ms". A chip in ms shows whole ms.

  Check: `test_camera_health`: badge, verdicts and log line as today; `test_controls`: the id with several cameras and
  without with one, whole ms.
- **C6. The readings are what the backend writes.** Problem **(seen)**: `RigCameraReadings` has fields some backends
  never write, shown as 0, NaN or empty, and `roll_offset`, which is set by hand; Vimba and the webcam stamp a frame
  with its arrival, so their latency is always 0. To do:
  - The classes follow what is written:

    | Fields                                          | OAK4       | OAK-D | Replay                   | Vimba | Webcam |
    |-------------------------------------------------|------------|-------|--------------------------|-------|--------|
    | `video_fps`, `video_low_fps`                    | yes        | yes   | yes                      | yes   | yes    |
    | `video_latency`, `video_latency_p99`            | yes        | yes   | yes                      |       |        |
    | `tracker_fps`, `tracker_latency`, `tracklets`   | yes        | yes   | yes                      |       |        |
    | `tilt_`, `roll_measured`                        | yes        | yes   | yes                      |       |        |
    | `tilt_`, `roll_corrected`                       | yes        | yes   | given a `TiltCorrection` |       |        |
    | `depth_fps`, `_latency`, `_latency_p99`         | with depth |       | with depth               |       |        |
    | `cpu`, `memory`, `temperature`, `link`          | yes        | yes   |                          |       |        |
    | `fov_factory`                                   | yes        | yes   |                          |       |        |

    `CameraReadings` is the first row: rates only. `RigCameraReadings` adds the next four. `DepthReadings`, beside them
    in `modules/camera/settings.py`, is the depth's row, shared by the OAK4 and the replay and written once; a camera
    class that has `DepthSettings` (deep_flow's) has it in its readings. The OAKs' own class in `oak_device` adds the
    last two. smile's `replay` group is a `RigCameraReadings`, without depth, which it does not record.
  - Playback fills the readings group of the app's camera, in no group of its own: `cpu`, `memory`, `temperature`,
    `link` and `fov_factory` stay unwritten there in `-sim`.
  - `CameraRates` writes the latency, the tracker's and the depth's values into a readings class that has them.
  - `roll_offset` goes into `RigCameraSettings`, agreed with the camera thread; `MountReadout` and `straighten` take it
    from there. The settings files of every app move it one level up, values unchanged (white_space's are not 0);
    smile's `replay` one goes. The move is made in what each file holds when C6 is built.

  Check: unit tests of which class has which fields and of `roll_offset` in `to_dict`; each settings file loads with no
  unknown key and the same `roll_offset` per camera.
- **C7. The whole.** Problem: the rows and the runs are only seen in an app. To do:
  - Each app `-sim` once, at the end, both new rows read by eye: deep_flow, low_flow, hd_trio, white_space, smile,
    about 1 minute each.
  - deep_flow live on the OAK4, about 1 minute: the camera's own drops reach the row as `Camera 0`.
  - deep_flow `-sim` about 1 minute, made to fall behind for 10 s by an uncommitted sleep in one stage's job: its chip
    is seen red, and no longer red 10 s after, its total kept.
  - The full suite in both venvs, and pyright.

  Check: each app's rows as C3 and C5 say; no test fails.

Documents, with the step that changes what they state: UTILS.md (the tally, the Stage's count; a stopped stage gets a
chip but no log line), PANEL.md (the third row, `Drops`; the chips' camera id), SETTINGS.md (`Pinned`), CAMERA.md
(health, readings, `roll_offset`), OAK4.md, INFERENCE.md, INPUT_THREADS.md, RECORDING.md, VIDEO.md, POSE.md and
SCREEN_RECORDING.md where they name a count; HD_TRIO.md, LOW_FLOW.md's and OAK4.md's measured tables keep their rows;
smile's SMILE.md and its README.md lines for `dropped_frames`; white_space's CALIBRATION.md (the `roll_offset` path,
`camera_health`).

## Rules topic C touches

- CLAUDE.md Concurrency: "A stage that drops an item shows the count to the user" (C1, C2, C3, C4)
- CLAUDE.md Naming: "Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change" (C4)
- CLAUDE.md Settings: "Prefer a description for every field and panel shown to the user" (C3)
- CLAUDE.md Settings: "Components take their settings object (or a `Group` of it) in the constructor, never as a global" (C4)
- CLAUDE.md Types: "Prefer `IntEnum` over string keys for dict lookups and identifiers" (C3)
- CLAUDE.md Time: "Read `time.perf_counter()` for every stamp and duration; `time.time()` and `monotonic()` step 15.6 ms on Windows, coarser than a frame" (C1)
- CLAUDE.md Composition and wiring: "Fix a problem where it is made, not where it shows" (C2)
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones" (C4, C5)
- CLAUDE.md API evolution: "Keep settings files in sync with code changes" (C4, C6)
- CLAUDE.md Plans and commits: "A plan step that is checked by a run or a test is one commit" (C1 to C7)
- CLAUDE.md Packages: "Inside a package, code that does the same is written once" (C6)
- camera.md: "The same setting has the same name on every camera" (C6)
- camera.md: "`oak_device/` holds only code that reads the same on depthai 2 and depthai 3" (C6)
- panels.md: "A component's monitors come last in its settings" (C6)
- docs.md: "State each fact in one place; elsewhere, link to that section instead of restating it" (C1 to C6)

## Rules it touches

- CLAUDE.md Concurrency: "A part that drops an item shows the count to the user" (A4, A8, A9)
- CLAUDE.md Time: "Downstream of the camera, take time from the frame or the tick instead of reading a clock" (A1, A6)
- CLAUDE.md Settings: "Keep `Field` descriptions to one short line of panel text: what the value is and its unit" (A2, A6)
- CLAUDE.md Settings: "Settings connect the user and a component, not two components" (A7; the hd_trio bind above)
- CLAUDE.md Naming: "Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change" (A2)
- CLAUDE.md Types: "Prefer `IntEnum` over string keys for dict lookups and identifiers" (A3)
- CLAUDE.md API evolution: "Keep settings files in sync with code changes" (A7)
- panels.md: "A component's monitors come last in its settings" (A7)
