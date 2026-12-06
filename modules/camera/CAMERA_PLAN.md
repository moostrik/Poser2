# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. What the scan of 2026-12-06 found

1. A lost device is seen late or never **(seen)**: the OAK4 reopens on a frame clock (`oak4/camera.py` `_watch_frames`,
   `FRAME_TIMEOUT` 5 s, `FRAME_CHECK`, `FIRST_FRAME_GRACE`, `_last_sign`, `_last_frame`), which cannot tell a lost
   device from a quiet one (a fed run waiting on its player, a slow pipeline) and waits 5 s; the OAK-D never notices
   (`oakd/camera.py` `_wait_open` waits for a stop or a Straighten), so it stays dead with `running` True until the app
   restarts. depthai tells it itself:
   - depthai 3.12.2 **(seen, `.venv` `depthai/__init__.pyi`, depthai-core v3.12.2 `DeviceBase.cpp`, docs Multi-Device
     Pipelines, Device loss)**: `Pipeline.setDeviceStateCallback(callback(device, state))` reports each `DeviceState`
     change (`RUNNING`, `DISCONNECTED`, `RECONNECTING`, `FAILED`) from the device's monitor thread, which must not block
     or stop the pipeline; `Pipeline.getDeviceState`, `Device.getDeviceState`, `Device.isClosed` read it. A missed
     watchdog ping or a failed watchdog write gives `DISCONNECTED`; our own `close()` gives `FAILED`. depthai reconnects
     by itself first: `maxReconnectionAttempts` is 1 by default, up to 10 s, then `RUNNING` again or `FAILED`, and a
     one-device pipeline stops at `FAILED`. Luxonis's Auto Reconnect example only sets the attempts and a callback that
     prints the `ReconnectionStatus`.
   - depthai 2.30 **(seen, `.venv-oakd` `depthai/__init__.pyi`, depthai-core v2.30.0 `DeviceBase.cpp`, `DataQueue.cpp`)**:
     no state, no callback, no reconnection. `Device.isClosed()` is `closed || !watchdogRunning`, true once the
     watchdog write fails or the monitor misses a ping; its docstring calls it thread-unsafe and possibly outdated. A
     `DataOutputQueue` that loses its link closes, and `get`/`tryGet` then raise `RuntimeError`; a queue with
     `addCallback` only goes quiet. Polling `isClosed()` is the one usable signal.
   - How soon **(deduction, from the watchdog in the source)**: USB, watchdog 1.5 s, at once when the write fails and
     within about 3 to 4.5 s when it does not; Ethernet (OAK4 only), watchdog 4 s, 8 to 12 s when the write does not
     fail, so it can be later than today's 5 s. `DEPTHAI_WATCHDOG` (ms) sets the watchdog.

   Do: both OAKs reopen on depthai's signal, by their own open path, which reads the link, the lens, the IMU and the
   clock offset anew. OAK4: `_open` sets `device.setMaxReconnectionAttempts(0)` (depthai's reconnect stays on the link
   it had and holds our queues and controls over it) and `pipeline.setDeviceStateCallback`, whose callback sets a lost
   flag and wakes `_wake` on any state but `RUNNING`; `_watch_frames` becomes `_wait_open`, a wait on `_wake` until a
   stop or the flag; the flag is cleared at each open, so the `FAILED` of our own close only wakes the retry wait.
   `FRAME_TIMEOUT`, `FIRST_FRAME_GRACE`, `FRAME_CHECK`, `_last_sign` and `_last_frame` go, and `ClipFeed.oldest_out`
   and `ClipInput.oldest_out`, whose one user is `_last_sign`; `SentClip.sent` and its docstring's "and the moment it
   was sent" go with them. `ClipInput` keeps at most `CLIP_WINDOW` (30, a second at 30 fps, in `oak4/clip_input.py`)
   frames in `_out` and in `_depths`, dropping the oldest past it: once the 5 s reopen is gone, a fed device that stays
   connected but stops answering no longer frees them through `ClipFeed.close` and they grow without bound **(seen)**;
   the video path holds only a few (the host's `CLIP_QUEUE_SIZE` 1, the clips Script's input, the output queue's
   `QUEUE_SIZE` 1) **(deduction)**; a frame that never comes back is counted as a clip drop already, by the gap a later
   one leaves **(seen, `ClipFeed.take`)**. The callback runs on depthai's monitor thread, and our own close's `FAILED`
   comes while `_close` waits in `Pipeline.stop`, `Pipeline.wait` and `Device.close`; all three release the GIL, so the
   Python callback runs then and the close does not deadlock **(seen, depthai-core v3.12.2 `PipelineBindings.cpp`:
   `stop` `call_guard<gil_scoped_release>`, `wait` `gil_scoped_release`; `DeviceBindings.cpp`: `close`
   `gil_scoped_release`)**. OAK-D: `_wait_open` waits on `_wake` until a stop, a
   Straighten or `DEVICE_CHECK` (0.5 s), and returns True (reopen) when `device.isClosed()`; a lost device is logged
   once. A device that stays connected but whose frames stop is not reopened; it is shown to the user only, which the
   stream's health does already **(seen, `StreamMeter.update` on the app's tick through `oak4.Camera.update`, `FPS`
   counting the gap still open: the rate falls to 0 with no frame arriving and the video turns amber, "video 0.0 fps
   of 30")**. Tests: `oak4/tests/test_retry.py` (`test_frames_that_stop_open_the_camera_again` becomes a state callback
   that reopens, `test_frames_that_come_keep_it_open` a `RUNNING` that keeps it, the `FRAME_CHECK` patch and
   `_last_frame` in `FakeOpenCamera` go, `test_a_wait_that_raises_closes_the_camera_and_logs_its_traceback` patches
   `_wait_open` in place of `_watch_frames`, the module docstring's "frames that stop open the camera again" becomes a
   lost device; new: a state callback fired during `_close` leaves the next open open), `oak4/tests/test_clip_input.py`
   (`ClipOpenTest`'s `FRAME_*` patches, `test_an_unanswered_send_opens_the_camera_again`, the `oldest_out` tests go;
   new: past `CLIP_WINDOW` frames out, `_out` and `_depths` keep the newest `CLIP_WINDOW`), `oakd/tests/test_retry.py`
   (a closed device reopens, an open one stays). Docs: CAMERA.md, The cameras' health (the `running` line: both OAKs on depthai's
   signal); OAK4.md, When the camera is not found (the 5 s and 15 s rows become the lost device), Fed a recording (the
   5 s unanswered send), The color warp (the 5 s reopen line).
2. Straighten at `PC` reopens the OAK-D for nothing **(seen)**: both apps pass `warp=cam.warp` whatever the
   placement, `oakd.Camera.start` binds Straighten, and `_calibrate` writes the calibration and reopens (about 8 s
   without video), while `_set_tilt` at `PC` never reads it. Who presses it with `reprojection_placement` `PC` loses
   the camera for nothing. Do: `_calibrate` logs and returns False when not `on_device`, as it does for clips. Docs:
   CAMERA.md, The OAK-D, Straighten: the OAK-D always has the warp group and its button **(seen, above)**, so "at `PC`"
   leaves "A camera whose frame follows the IMU ... has no warp group and no button" and joins "With no IMU reading,
   with clips or with `tilt_correction` off it logs and does nothing".
3. A clip frame of the wrong size is dropped uncounted **(seen)**: `oak4/clip_input.py` `ClipInput.send` warns once
   an open and returns, with no sequence number, so no gap and no drop count shows it (CLAUDE.md: "A stage that drops
   an item shows the count to the user"). Do: count it into the camera's clip drops: `ClipFeed.open` hands `ClipInput`
   the camera's `clip_drops`, and `send` adds the frame to it and warns **(deduction: a gap would show it only when a
   later frame comes back, never for a recording whose every frame is the wrong size)**. Test:
   `test_a_frame_of_another_size_or_layout_warns_once_and_is_not_sent` also checks the clip drop count (2). Docs:
   OAK4.md, Fed a recording: the frame of another size is counted as a clip drop.
4. `replay.Camera`'s three `add_*_callback` refuse a callback once it runs **(seen)**, a guard from before the lists
   were a `utils.Broadcast`; CAMERA.md's contract says a callback can be registered at any time, and a late caller
   gets only a warning. Do: drop the three guards.
5. Exports no other package uses **(seen)**: `oak4/__init__.py`'s `Oak4DeviceReadout` and `Oak4ExposureSettings`,
   `oak_device/__init__.py`'s `TRACKING_STATUS` ("Its `__init__.py` holds what other packages use"). Do: drop them
   from the `__init__` lines; their tests import the files absolutely.
6. Documents that say what the code does not **(seen)**: CAMERA.md, The OAK-D, The IMU says the node is always
   created, but `oakd/pipeline.py` adds it only without clips, and the OAK4 subscribes without `getConnectedIMU`;
   `oakd/imu.py` `IMU_BOARD_ROLL` and `oakd/pipeline.py` `add_imu` point to "the mount readout", a section that is gone
   (now The OAK-D, The IMU's turn); `oakd/models.py` points to blobconverter where CAMERA.md says tools.luxonis.com;
   OAK4.md, Tilt correction keeps "A possible fix: ..." for what it calls accepted; OAK4.md's tables read
   "pose stages   ," with the spaces of a rename. Do: correct each where it stands.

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

## Rules it touches

- A document describes what is built; what is not built is in the plan
- Inside a package, prefer writing code that does the same once
- Its files each hold one class or one subject, named after it
- Prefer composition over inheritance for runtime assembly
- Prefer a shared class that holds only what all its users have
- Prefer one settings class for a component's own settings
- Components take their settings object (or a `Group` of it) in the constructor, never as a global
- Settings connect the user and a component, not two components
- Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from settings
- A panel holds the settings of its classes, a group each, in the order of its pipeline or execution
- Within a group, prefer the fields in the order the code uses them
- When a settings path reads wrong, fix the structure it comes from, not the name
- `oak_device/` holds only code that reads the same on depthai 2 and depthai 3
- The same setting has the same name on every camera
- Keep settings files in sync with code changes
- Remove obsolete pathways instead of leaving parallel legacy ones
- A stage that drops an item shows the count to the user
- Its `__init__.py` holds what other packages use
- Fix a problem where it is made, not where it shows
- A thread that waits for a moment waits on a `utils.Waker`; a wait's timeout (`Event.wait(t)`, `Queue.get(timeout=t)`) ends on Windows' 15.6 ms tick
