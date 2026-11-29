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

## M. The player plays what the folder holds

- **M1. The track pick goes; the panel shows the folder's tracks.** Problem: the player's checklist
  (`PlayerSettings.tracks`, saved) lets a user untick a track the app needs. With `CONFIDENCE` unticked in deep_flow
  the player hands each depth on without its confidence and the uploader drops it: no depth, one error in the log that
  does not name the pick **(seen)**. The pick is saved, so it lasts past a restart. The user of the panel notices it,
  as a picture without depth **(deduction)**. Whether fresh or recorded data plays is the models' own switch
  (`person_detector.enabled`, `pose.enabled`), so the pick is a second one **(deduction)**. A settings file without a
  saved pick plays video only, the field's default **(seen)**; M1 fixes that too.
  Accepted: M1 also closes the only route to the camera's own keypoints when a chunk holds poses; no recording holds
  both and no camera sends keypoints today **(seen)**.
  To do, in `modules/recording/player/player.py`: `tracks`, `_on_tracks` with its bind and unbind, and `_picked` go,
  and `Player.tracks` is `expected_tracks` (`Field.INIT`), kept from the constructor. `held_tracks` stays
  `Field[list[Track]]`, `access=Field.READ`, not saved, and becomes visible, labelled "Tracks": the panel's checklist,
  locked, a read-only list of every track, the held ones lit, the others dimmed (Matthias). A list's default cannot be
  empty (`Field`), so the constructor writes `[]`, and `_reset_readouts` again at a stop. A start after a stop does not
  probe **(seen)**, so `_prepare_folder` keeps the probe's tracks on the player and the START message writes them
  to the field, after a prepare or without. Missing expected tracks are named only by the log warning, which stays, as
  does the probe (`RecordingFolder.probe`).
  `Player.plays`: the app expects the track and the chunk holds it. `ChunkReaders` is unchanged: it plays the tracks it
  is given, so low_flow still decodes no depth.
  The probe's known limits, left as they are: VIDEO is always in it, also for a refused, unreadable or missing folder;
  a cut-off `.mkv` counts as video and depth; only camera 0 is read.
  Files: `player.py` (its module docstring, `Player.plays`' docstring and the comment at `Player.tracks` too);
  `scripts/pose_recording_probe.py` (its `tracks` write, the import and the docstring's "picked");
  `simulator.tracks` out of the seven settings files: deep_flow, low_flow and hd_trio `studio.json`, hd_trio
  `umu.json`, white_space `public.json` and `studio.json`, smile `Smile.json` (the recorder's own `tracks` in them
  stays); RECORDING.md (Playback's two paragraphs on the tracks, and "the track not picked" under The recorded poses);
  `modules/recording/player/tests/test_player.py` and `test_in_out.py`, `modules/recording/tests/recordings.py` and
  `test_round_trip.py` (their `settings.tracks =`); `modules/panel/tests/test_controls.py`.
  `Field.items`, and the greying by `options` in the panel's `SortableList`, go with the pick, their only user
  **(seen)**; they came in with it (9afef02f). In `modules/settings`: `field.py`, the `items` parameter and attribute,
  and the checklist in the comment at `options`; `mirror.py`, "items" in `_REFERENCES`; SETTINGS.md, `items` in the
  list of panel hints. In `modules/panel/controls.py`, `SortableList`: the docstring's sentence on `items` and
  `options`; `pickable`, `_pickable` and the `_changed` override, so the base's serves; the pickable part of the row's
  dimming and the checkbox's `disable` in `_rebuild`; `hidden` in `_apply`; the `& set(self.members)` in `_take`;
  `members` is the enum's again. The locked list needs no new code: `_rebuild` dims a row on `is_active` and tints
  it, apart from `pickable`, and draws no checkbox when locked **(seen)**. `Field.options` stays, for text_select,
  path_select and timeline, with `Control._watched`, the mirror's reference and PANEL.md's line on it. The checklists
  left (hd_trio's `states`, the panorama's `parts`) and the playlists name neither **(seen)**, so they show as now
  **(deduction)**.
  Checked by the unit tests of `modules/recording`: the list empty before a folder opens, its tracks when one opens,
  empty at a stop, its tracks again at the next start, and VIDEO alone for a missing folder; the warning as before; a
  player that does not expect DEPTH hands on none of a recording that holds it, as low_flow's; `TracksTest` keeps its
  not-saved assertions for `expected_tracks` and `held_tracks`, loses the pick's tests, and gains that an old `tracks`
  key is ignored. `modules/panel`: `SortableList`'s `_take` and `_apply`, for a checklist, a playlist and an order.
  `modules/settings`, the guard tests and pyright. One deep_flow -sim run on `20261112-125832_measure_v2`, the folder
  set for the run and not saved (`studio.json` names another): it opens, the list lights VIDEO, DEPTH, CONFIDENCE
  and TRACKLETS, POSES is dimmed and named by the warning, its depth arrives. Rules: "Fix a problem where it is made,
  not where it shows", "Settings connect the user and a component, not two components", "Remove obsolete pathways
  instead of leaving parallel legacy ones", "Keep settings files in sync with code changes", "Keep `Field`
  descriptions to one short line of panel text: what the value is and its unit".

## Open

- deep_flow's motion smoothing to be retuned by eye: since the view takes the frame's own lens (0b55b0ae) its x/y
  metres are about 1.66x larger live, and the 1€ smoothing opens on the larger of the x/y and z speeds, so its
  `z.rest_speed` and `z.halving_speed` sit differently against the x/y motion (Flow Fluid3D, 2026-11-28)
  **(deduction)**. The view's metres themselves are exact **(seen: checked level and at 30° tilt)**.
- deep_flow's view metres against a measured distance: not checked. The view takes the field of the picture it
  shows, which the IMU's tilt correction fits to the frame: 108.7° live on 2026-11-28 and 82.2° on the
  20261112-125832_measure_v2 replay, where the lens gives 79.4° and the settings said 80 **(seen)**; the live camera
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
