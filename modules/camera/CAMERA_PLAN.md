# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`,
the capture match) is read by every app and by inference, recording, tracker and render. The backends are each one
kind of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow
and smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## Open

- Detection in every app, live and in playback (Matthias, 2026-11-25). Today one flag means two things:
  `camera.yolo` (INIT) builds the OAK-D's own detector live and the PC detector in replay, so the two can't be set
  apart, and the PC detector exists only in replay (`white_space/main.py:82-92`, `hd_trio/main.py:86-94`) **(seen)**.
  `person_detector.enabled` defaults to True and no settings file saves it; with it off the model is still loaded
  and warmed up (`person_detector.py:34`, `:59-65`) **(seen)**. The design, each module agnostic and the app
  combining them:
  - Playback shows the tracks the app expects (deep_flow images and depth, white_space images and tracklets, and so
    on, declared by the app), in a track widget: the enum widget's row of boxes, but each box toggles on its own (an
    `IntFlag`), and a box whose track the recording does not hold is greyed out and can't be clicked. Tracks the
    recording holds but the app doesn't expect are not shown. The selection is a setting, saved in the settings
    file, all expected tracks on by default; which tracks the recording holds is read when it opens and never saved,
    so a track switched on plays whenever the recording holds it (Matthias, 2026-11-25). Whether the panel can grey
    out a box is not checked; the widget is panel work.
  - Each inference step has its own `enabled`, on by default for the steps the app needs; the PC detector (YOLO
    with SORT) is off by default in white_space and hd_trio. The app builds it whenever it is on, live and in
    playback.
  - One rule: when a source hands on boxes and the PC detector is on, the PC detector's boxes are used. Live, the
    OAK's own YOLO is the source's boxes, as the recorded tracklets are in playback, so live and playback follow the
    same rule **(deduction)**.
  - Both on: the recorded or device tracklets still arrive and go unused, at next to no cost **(deduction)**. Both
    off: no boxes and no players, a valid choice, no warning.
  - `camera.yolo` then means only the camera's own detector.

  To check when it is built: the recorder expects the device's tracklets whenever the input is not a replay
  (`white_space/main.py:124-126`) **(seen)**; with the PC detector on it records SORT's. deep_flow and low_flow read
  `person_detector.enabled` too (low_flow's settings file saves it off) **(seen)**, and follow the same design. The
  cost is GPU time per image per camera (not measured live).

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
- `.claude/rules/pose-processing.md`, "across the crossing and an async step the latest record is held": stale, the
  async step went in D3; for the rules thread
