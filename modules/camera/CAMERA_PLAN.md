# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`,
the capture match) is read by every app and by inference, recording, tracker and render. The backends are each one
kind of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow
and smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## B. Capture times later than now

One OAK4 open in seven ran 0.33 s ahead of now for its first 9.9 s, all streams, until depthai's next clock sync; the
OAK-D had none ([Capture time](oak4/OAK4.md#capture-time)) **(seen)**. Our close completes on the PC: every live OAK4
run logs CLOSED after `device.close()`, and the four live runs with the warning each started 3 to 16 s after the
previous run's CLOSED **(seen)**. The camera runs depthai 3.11.0 and Luxonis OS 1.45.0 **(seen)**. depthai 3.12.0:
"Resolved a firmware crash when a device is opened right after the previous session closes (USB, OS >= 1.41.0)" and
"[RVC4, OS >= 1.47.0] depthai-gate v0.0.30 * Resolved issue where firmware would crash because gate would accept new
session before the old process had exited"; no note names timesync **(site fact, the release notes)**. That the
camera's side of the last session was not finished is **(deduction)**.

- B1. depthai in `.venv` to the latest release, confirmed on PyPI: the `oak4` group in `pyproject.toml`, `uv.lock`,
  `.venv` rebuilt with `scripts\install.bat`. Checked by the camera unit tests and one deep_flow open (about 1 min).
- B2. The OAK4's Luxonis OS to the latest: `oakctl self-update`, then `oakctl device update`, over USB with the
  camera on steady power; its version read with `oakctl list` before and after. Checked by one deep_flow open (about
  1 min).
- B3. The open-after-close probe again (about 8 min): seven opens each its own process, five straight after a close
  and two after 10 s, and seven deep_flow runs, each started right after the last closed. Recorded per open: each
  message's `getTimestampDevice()` beside its synced stamp, and when the camera is listed free again after the close.
  The result goes in OAK4.md; a fix is planned only if the problem persists.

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

- Run a test of the app or a GPU harness only on the user's go, and only what the plan names: B1, B2, B3
