# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`,
the capture match) is read by every app and by inference, recording, tracker and render. The backends are each one
kind of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow
and smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## B. Capture times later than now

One OAK4 open in seven started with a wrong clock mapping: every stream's capture times drifted ahead of their
arrivals to about 0.33 s after now, and depthai's first remapping, 9.9 s after the first message, set them right in one
step ([Capture time](oak4/OAK4.md#capture-time)) **(seen)**. The OAK-D had none in seven
([Capture time](CAMERA.md#the-oak-d)) **(seen)**. `capture_time` stamps a message after now with its arrival and
warns once a run, so the panel does not show how many there are **(seen)**. Arrival stamps put color and depth of one
capture further apart than `CAPTURE_TOLERANCE` (their latencies differ by about 7 ms), so for those 10 s the syncs
pair no depth **(deduction)**. Matthias sees wrong times often when an OAK4 app opens right after another app closed
**(site fact)**.

- Question for B2: neither planned fix fits. The negatives do not end within the first seconds, and they do not last
  the run: they last until the first remapping, about 10 s. Holding the frames (counted in a READ field
  `early_frames`) keeps every time right but leaves the camera dark for those 10 s; stamping from the arrival less a
  measured latency keeps the frames but has no right latency to take at an open that starts wrong, and pairs depth
  only within the arrivals' jitter.

## Open

- The OAK4 is to run standalone, as an OAK App **(site fact)**. Depth alignment then needs a home: `ImageAlign` is
  the only alignment on the camera and fattens near objects ([Depth](oak4/OAK4.md#depth)), and its firmware cannot be
  changed. The options are to keep sending raw depth with its `DepthAlignment` to a PC that runs `DepthAlign`, or to
  run the same reprojection as a host node on the camera's CPU, whose speed for 144,000 points a frame has not been
  measured. A Script node is too slow for it **(deduction)**. Nothing to do until the OAK App is planned; its first
  step then is that measurement.
- The depth's drops. The OAK4's depth `Sync` (`add_depth`) pairs a depth and a confidence from one `NeuralDepth`
  with one stamp, so it should never let one go **(deduction)**. A capture NeuralDepth does not make shows as
  `depth_fps` below `video_fps` **(seen)**. Both syncs that pair color and depth count the color frames left without
  depth, as `MissedParts` part `depth` **(seen)**. The recording sync shows it on the recorder's panel as
  `missed_depth`, from each recording's first capture. The inference sync (`InferenceFrameSync`) sends no frame
  without its depth where the app has depth, and logs the count in its warning, but its READ field `misses` holds only
  the depths without an image (part `image`), so the panel does not show the color frames it let go. A READ field
  for them beside `misses` is the step to write, in the inference package's plan.
- Feeding the OAK4 a recording, when an OAK4 app needs it; no OAK4 app is fed one, and depth is not fed back
  (Matthias, 2026-11-23 and 2026-11-24). One input node, its queue from `createInputQueue()`, as the frames source in
  place of `add_camera`'s (OAK4.md, The backend); `oak4.Camera(settings, cam_id, clips: ClipSource | None = None)`
  as the OAK-D's camera with clips, with no Neural Depth, no sensor controls and no IMU; the fed frame stamped with
  its recorded capture, as the OAK-D's. The Player is built with `nv12=True` in the OAK4 apps **(seen)**, so a clip
  frame needs no conversion, only its strides and planes. First a probe with the OAK4 attached, on Matthias's go: the
  crops and their keypoints land in the frame (an `ImgTransformation` made from the recorded lens and size, through
  `FrameCropper` and `remapPointTo`), a stamp set on the host frame comes back through `capture_time`, and 720p NV12
  sent at 60 fps holds the rate **(deduction, not run)**. deep_flow and low_flow have no `replay` switch; their -sim
  always runs `replay.Camera` **(seen)**.
- An OAK-D fed clips numbers its tracklets after the clip frames, so a clip frame the host queue let go
  (`dropped_clips`) is a gap in the tracklets too, and counts in `dropped_detections` as well **(deduction)**.
  Whether that needs telling apart waits on a -sim run that drops clips.
- Upside-down camera. The warp treats `flip_v` as a pure mirror of the delivered frame, and the panoramic tracker
  turns a flipped camera's boxes over with `flip_v_roi` before reading rows (tracker B12, 208def79) **(seen)**. If
  `flip_v` is ever used for a camera mounted upside down, the warp's tilt (the OAK-D's `clip_warp_mesh` negates tilt
  and `lens_center_y` for `flip_v`) and the tracker's row model need a look **(deduction, untested; all cameras run
  `flip_v` off)**. The OAK4 flips by `flip_v` in its warp mesh (`add_warp`, tilt 0.0) and, for a color camera, on
  the host (`flip_v_on_host`) **(seen)**. Nothing to do until a camera is mounted upside down.

## Rules it touches

- A part that drops an item shows the count to the user: B2
- Stamp a frame once, where the backend hands it over: B2
