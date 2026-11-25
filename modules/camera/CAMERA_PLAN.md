# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`,
the capture match) is read by every app and by inference, recording, tracker and render. The backends are each one
kind of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow
and smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## Open

- Skipped poses and the pose smoothers. Under topic D a skipped pose goes on as NaN points; pose's own smoothers
  (`ArrayEuroSmooth`, `ArrayEmaSmooth`) restart a joint on a single NaN **(seen)**, and deep_flow and hd_trio have no
  point filler before them (white_space has one) **(seen)**, so each skip would make their points jump. A missing
  joint should not reset its smoothing, at least not directly (Matthias, 2026-11-25). For later; who fixes it is
  decided later.
- The next crop from the previous pose's keypoints: real-time top-down pose systems (MMPose's RTMPose pipeline) take
  a player's next crop from the last pose and run the detector only to find new or lost players **(deduction, not in
  our code)**. For later (Matthias, 2026-11-25).
- Box prediction stays: boxes are an estimate, and with a host detector they may come a frame late too; inference
  predicts them to the image's capture time anyway. The prediction lives in inference for now; when a better tracker
  answers "a box at time t", the predictor moves there (Matthias, 2026-11-25).
- A better tracker, one that answers "a box at time t" for any reader. A detector's tracker, on the camera or the
  host's SORT, keeps a filter only to associate and hands on the detected box **(seen:
  `tracker/sort_tracker.py`)**; every source's boxes come late, so inference's filter is the one estimate
  anyone reads. Recorded tracklets carry their frame's capture time and are played their recorded `tracklet_latency`
  after it, as live **(seen: `replay/camera.py` `_queue_recorded`, RECORDING.md)**, so inference predicts them as it
  does live. For later (Matthias, 2026-11-25).
- Host detection live for white_space and hd_trio: the app turns its `enabled` on and the OAK-D's on-device YOLO
  off. YOLO is inference's last model on the same uploaded image, and the SORT tracker in `modules/tracker` hands its
  boxes on for the next image (built in D4 for -sim), so the pose stage never waits for detection, and the image is
  uploaded once and cropped once. Boxes of the image's own capture time and possibly a higher frame rate, as the
  OAK-D's 23 fps is its detector's limit **(seen: CAMERA.md)**; the two tiers stay. The cost is GPU time per image
  per camera (not measured live). Matthias's question, for later (Matthias, 2026-11-25).
- The models' GPU order. Every model worker runs on a plain `torch.cuda.Stream()`, so the pose model, the segmenter
  and YOLO share the default CUDA stream priority **(seen: `ModelWorker._prepare`)**; ONNX Runtime and TensorRT run
  their kernels on that stream (`user_compute_stream`, `execute_async_v3`) **(seen)**. Today the order is the CPU's
  submission order only: the crop models first, YOLO last. A per-worker `torch.cuda.Stream(priority=…)` would make
  the GPU order follow each app's model order **(deduction, untested)**. It is a speed-up: baseline / change /
  baseline, and Matthias's decision.

- Capture times after now. On depthai 3.12.2 and Luxonis OS 1.49.1 none of thirteen opens had one, where one of seven
  had on 3.11 and 1.45.0 ([Capture time](oak4/OAK4.md#capture-time)) **(seen)**; thirteen is too few to call it gone
  **(deduction)**. `capture_time` warns once a run, so the apps' logs show whether it comes back.
- First opens that fail. Four of those thirteen opens failed their first try and got in on the backend's retry, 5 to
  37 s after the start **(seen)**; the probe read the device list from another process all along, which may have
  caused it **(deduction)**. The apps' logs show whether an app's open retries without such a reader.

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
