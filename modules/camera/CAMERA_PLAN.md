# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by inference, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. The IMX378's lens in its 1080 and 4K modes

- **A1. The intrinsics are asked for the part of the sensor the mode reads.** Problem: `read_lens_calibration` asks the factory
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

## C. The camera's straightened chain runs in BGR

- **C1. At `DEVICE` the color OAK4's frame is BGR from the camera node to the PC.** Problem: at
  `reprojection_placement` `DEVICE` the color frame goes NV12, BGR, perspective warp, NV12 (`add_color_warp` in
  `oak4/color_warp.py`), because a perspective transform of NV12 misplaces the chroma **(seen)**. Fed at 60 fps over
  USB, the frame latency is 10.0 ms at `HOST` and 25.0 ms at `DEVICE`; live, 28.0 and 39.3 ms (d50c39e5, OAK4.md)
  **(seen)**. How much of that is the two conversions is **(not known)**. NV12 was chosen for its lower latency to the
  PC, and `HOST` keeps it (Matthias, 2026-11-30). To do:
  - Live: `add_camera` (`oak4/pipeline.py`) requests `BGR888i` at `DEVICE` instead of NV12, the crop and the
    undistortion as they are. Interleaved, as `nn_frame_type` gives `BGR888i` for all three chains' models (the pose
    archives name no type) **(seen)** and the PC's upload reads BGR interleaved **(seen: `ImageUpload`)**. The models'
    own `ImageManip`s stay: they scale and crop. At `HOST`, and for the grey frame, nothing changes.
  - The warp: `add_color_warp`'s `to_bgr` node and `ColorWarpNodes.bgr` go; `_set_warp` gives `BGR888i`, and the
    output's `setMaxOutputFrameSize` is 3 bytes a pixel. `add_warped_clips` loses its `warp.bgr`.
  - Fed: the recording goes in as BGR at `DEVICE`, else `to_bgr` would have to stay. low_flow's player decodes to BGR
    there (`Player(nv12=...)` in its `main.py`), and to NV12 at `HOST` and with `replay` on, as today. `ClipInput.send`
    takes a frame in either layout, by its shape. A straight recording at `DEVICE` then goes in and comes back as BGR,
    without a warp.
  - The PC: `_video_callback` (`oak4/camera.py`) hands on a BGR frame as `getCvFrame`'s, `nv12` False; that branch is the
    grey one's and passes no `sent` and no clip's readings **(seen)**, so it gets both. `ImageUpload` needs no change:
    both its paths read BGR, by `CameraFrame.nv12` and the array's dimensions **(seen)**. `BatchUploader`, the recorder's
    `StreamWriter`, `straight_image` and `bgr_frame` take BGR already **(seen)**.
  - The probe (`scripts/oak4_probe.py`) feeds BGR at `DEVICE`, and its comparison and images take either layout.
  - Documents: OAK4.md (the color path, the color warp, fed a recording), `add_camera`'s, `ColorWarpNodes`',
    `ClipInput`'s and `messages.py`'s docstrings where they say NV12.

  A BGR frame is twice NV12's bytes: at `P800`, 60 fps, 1143 Mbit/s against 571 **(deduction)**, over Ethernet's
  expected 800. low_flow runs `DEVICE` on USB, with `ethernet_resolution` `P800` as the fallback **(seen)**, so
  `DEVICE` over Ethernet would not hold 60 fps **(deduction)**. Fed, the frame crosses USB as BGR twice, where today it
  does as NV12, so a fed latency is worse than live's by the extra bytes going in **(deduction)**.

  Not known: whether the OAK4's camera node gives BGR at our size and rate without an ISP-side cost (OAK4.md's color
  path, 720x720, no undistortion, on USB: BGR then `ImageManip` 33.9 ms, NV12 24.9 **(seen)**; it does not say what
  part is the BGR); whether an exact identity is still no transform to the node on BGR (`MIN_PERSPECTIVE`).

  Check: unit tests (`test_clip_input.py`: a BGR frame goes in and comes back with its readings and its source frame;
  `test_color_warp.py`). The probe at 60 fps on USB, `DEVICE`, the three chains, fed `20261112-130105_show_v2` from
  frame 600 with `--swing 5`, as in B4, 10 s each after 3 s: rate, drops, the colors against the PC's straight image,
  and the latency per stage (Matthias, 2026-11-30), from the send to its arrival on the PC, median and p95. One live
  open (`P800`, `--no-depth`, `DETECTOR`, 600 frames), without a player, as there is none at the studio: rate, drops and
  the warped frame's latency from its capture, median and p95. All of it on today's path (NV12, BGR, NV12) and on the
  BGR path; today's is run first, in the same session, with the probe's additions and before the pipeline changes: 6 fed
  runs and 2 live opens in all. The boxes' and the keypoints' latency come from the fed runs only. The stages:

  | Stage              | `DETECTOR`              | `ONE_MODEL`                         | `TWO_MODELS`                            |
  |--------------------|-------------------------|-------------------------------------|-----------------------------------------|
  | The warped frame   | the frame's arrival     | the frame's arrival                 | the frame's arrival                     |
  | YOLO's boxes alone | the tracklets' message  | in one message with their keypoints | the tracklets' message, before the join |
  | The pose keypoints | none                    | in one message with their boxes     | `GatherData`'s message, before the join |

  The probe cannot give this today **(seen)**: fed, a `TWO_MODELS` message reaches it only after `KeypointJoin`, whose
  arrival is that of the half that released it; live, it prints the mean and the maximum of the smoothed readings. To
  do in the probe: it takes the two halves' times at `KeypointJoin.put_tracklets` and `put_keypoints`, by wrapping them
  on the camera's own join, so no output is added to the pipeline; and live it keeps each frame's own latency.
  The boxes come through the device's tracker, which the PC's boxes always do, so their time holds it.
  Boxes and keypoints are reported over the frames with a player, as a frame without one has no keypoints.

  The numbers there are already, fed and `DETECTOR` live, of today's path, all **(seen)**:

  | Measure                               | `DETECTOR`     | `ONE_MODEL`    | `TWO_MODELS`   |
  |---------------------------------------|----------------|----------------|----------------|
  | Frames sent / back                    | 780 / 780      | 780 / 780      | 780 / 780      |
  | Fed, frames, median (p95)             | 25.0 (27.0) ms | 25.4 (27.3) ms | 25.0 (31.0) ms |
  | Fed, boxes and poses, median (p95)    | 26.1 (32.6) ms | 25.1 (26.9) ms | 49.0 (61.7) ms |
  | Off the PC's frame, BGR levels        | 1.44           | 1.44           | 1.44           |
  | Live, capture to PC                   | 39.3 ms        |                |                |

  The arrival is stamped before the PC's copy out of the message **(seen: `_video_callback`)**, so the probe's latency
  holds neither that copy nor the upload, which are of twice the bytes; `scripts/gpu_input_timing.py` times the upload
  of both layouts, the copy is timed in the probe, and both count in the frame's total. If BGR's total latency is not
  lower, the step stops and reports.
  Rules: "Prefer the design with the lower latency, measured in the context of the app", "Avoid unnecessary copies".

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
- The comparison of low_flow's producers of poses ([LOW_FLOW.md](../../apps/low_flow/LOW_FLOW.md)): live, one sanity
  check of about 30 s, once a player is there.
- The same comparison with more players (2 and 3), by Matthias's word.
- A grey OAK4's device warp does not start on RVC4, so it delivers no frames (OAK4 Pro W, depthai 3.12.2:
  "Unsupported interpolation type: -1" without an interpolation, "WRAP: Assert (hWarp != NULL)" with BILINEAR)
  **(seen)**; no app runs one. Grey with depth waits for it: a grey OAK4 with depth drops every depth frame, as `DepthFrames`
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
- Prefer a PC stage for every stage a camera runs on its device, depth aside (low_flow's `CAMERA` goes against it on purpose, to compare)
- Use the terms in `.claude/rules/glossary.md`
- Use a `Protocol` for what a consumer needs from a collaborator
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names
- The parts of one capture carry one stamp
- Prefer the design with the lower latency, measured in the context of the app
- Avoid unnecessary copies
- Only the tracker ends a player
- A stage treats a missing value the same whatever its cause
- A stage inside the data pipeline has its own thread only when it blocks or would hold up the others
- Name public data-flow methods by execution timing
- Prefer a description for every field and panel shown to the user
