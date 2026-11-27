# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`,
the capture match) is read by every app and by inference, recording, tracker and render. The backends are each one
kind of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow
and smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## C. One contract for every camera

Every camera has the same settings and options as far as its device allows; its pipeline holds only the stages its
settings ask for; what it runs on its device, depth aside, the PC can run too; it is agnostic of the stages before
and after it, and the app wires which stage runs where. A frame carries what was true at its capture (Matthias,
2026-11-27). The OAK4's frames carry `FrameReadings` (tilt, roll, exposure, ISO), the OAK-D's none **(seen)**, so a
raw OAK-D clip has no tilt to warp by.

C1. The OAK-D's frames carry `FrameReadings`: the latest IMU tilt and roll (`roll_offset` off, as the OAK4's) and
the frame's exposure and ISO (`ImgFrame.getExposureTime`, `getSensitivity`, `oakd/camera.py`). The recorder writes
them as the OAK4's (`recording/chunk.py` writes `frame.readings` whatever the camera) **(seen)**. `ClipSource` offers
only `add_frame_callback` **(seen)**; it gains the chunk's info, handed once at open before the first frame:
`ChunkInfo.straightened` (C9) and the first frame's readings, from which the OAK-D builds a raw clip's mesh; with none
recorded, `view_tilt` and roll 0 (`ClipSource`, the Player, `oakd/camera.py`). Tests: `oakd/tests` a frame with its
readings; `recording/tests` an OAK-D chunk round-trips them; the Player hands the info before the first frame. Docs:
CAMERA.md, RECORDING.md. Check: white_space -sim on ICK as before.

C2. The OAK-D's system readings and link, as the OAK4's: `cpu`, `memory`, `temperature` from depthai 2's
`SystemLogger`, `link` from `getUsbSpeed`, cleared at close (`oakd/pipeline.py`, `oakd/camera.py`; depthai 2's calls
to confirm against its stubs). Tests: `oakd/tests` the readings from a logger message, their clearing. Docs:
CAMERA.md (the readings). Check: white_space -sim; on his go, white_space live, the four cameras' readings.

C3. `model_chain` on the OAK-D as on the OAK4: `OFF` or `DETECTOR` (its YOLO and tracker) replaces `yolo`; `square`
stays, it picks the camera's own detector (Matthias, 2026-11-27). `ModelChain` and the `model_chain` field move from `oak4/models.py` and
`oak4/settings.py` to `modules/camera/settings.py` (`RigCameraSettings`), written once; a backend refuses at open a chain it cannot run. Callers: `oakd/camera.py`,
`oakd/pipeline.py`, white_space's and hd_trio's `main.py` (`camera.yolo`) and settings files,
`scripts/white_space_probe.py`. Tests: `oakd/tests/test_pipeline.py`, `test_camera_pipeline.py`, a pose chain
refused. Docs: CAMERA.md, TRACKER.md (`camera.yolo`). Check: white_space -sim on ICK as before.

C4. One set of sensor controls for both OAKs, in `oak_device/` (Matthias, 2026-11-27). Today a shared color control,
seven more in the OAK4's subclass (`oak4/control.py`), the OAK-D's mono exposure written again (`oakd/control.py`),
the IR lights in the OAK-D's mono and the OAK4's color settings **(seen)**. Becomes: `sensor` (`SensorSettings`,
`SensorControl`) for what every sensor has (auto exposure, exposure, ISO, exposure lock and compensation, exposure
region, anti-banding), `color_sensor` (`ColorSensorSettings`, `ColorSensorControl` on it) for what only color has
(white balance and its lock, brightness, contrast, saturation, luma and chroma denoise, sharpness), `ir_lights`
(`IrLightSettings`, `IrLightControl`) the device's; the OAK-D's mono takes `SensorControl` alone. Max ISO
(`auto_iso_limit`) stays the OAK4's own (`Oak4SensorSettings`, `Oak4SensorControl`), with its IMX586's exposure and
ISO ranges, as depthai 2 has no `setAutoExposureMaxISO` **(seen)**. The exposure region is sent as the box round its
corners inside the sensor: the OAK4's through its first frame's transformation, the OAK-D's through its warp
(`oakd/warp_mesh.py`, `frame_to_sensor`). white_space's `mono_auto_exposure` is `auto_exposure`. Callers:
`oakd/settings.py`, `oak4/settings.py`, `oakd/camera.py`, `oak4/camera.py`, `scripts/oak4_probe.py`, every OAK
settings file (keys move; a mono camera's file loses its color group). Tests: `oak_device/tests` the three controls,
`oak4/tests/test_control.py` max ISO, `oakd/tests/test_warp_mesh.py` the warp's map. Docs: CAMERA.md, OAK4.md,
white_space CALIBRATION.md. Check: white_space and deep_flow -sim; on his go, white_space live, each new control
moving the image.

C5. One tilt for every rig camera (Matthias, 2026-11-27). The OAK-D has `view_tilt` (INIT, where the straight image
looks, sizing the frame) and always corrects; the OAK4 a `tilt` group (`enabled`, a live `offset`) and no `view_tilt`
**(seen)**. The OAK4 turns by `tilt + offset` (`tilt_correction.py`) **(seen)**, so `view_tilt` is −`offset`; that they
name one window **(deduction)**. Becomes: `view_tilt` and `tilt_correction` (off: the window at `view_tilt`, roll 0)
in `RigCameraSettings`, INIT on both; the OAK4's `tilt` group, its live trim and the test by dragging it (OAK4.md)
go. Callers: `oakd/settings.py`, `oakd/camera.py`, `oak4/settings.py`, `oak4/camera.py`, `geometry/tilt_correction.py`,
deep_flow's, low_flow's and smile's settings files (`tilt.*`). Tests: `geometry/tests/test_tilt_correction.py`, the
OAK4's frame tests. Docs: CAMERA.md, OAK4.md. Check: deep_flow -sim, its horizon as before.

C6. Straighten, an explicit calibration of a device warp (Matthias, 2026-11-27). A device warp's mesh is fixed per
open in both depthai versions **(seen in Luxonis's docs)**; today the OAK-D saves its IMU reading by itself whenever
it moves `TILT_STEP` (`oakd/stored_orientation.py`) **(seen)**, changing the calibration unseen. Becomes: the stored
tilt and roll are two `READWRITE` fields and the `straighten` button in `RigCameraSettings`, beside C5's `view_tilt` (a `READ` field is not saved,
an `INIT` one not written after `initialize()`, SETTINGS.md) **(seen)**, starting at 0 and 0; the build copies each
camera's reading stored today into its settings file once. The button, for each camera whose reprojection
runs on the device (the OAK-D, the OAK4's grey frame), "Rebuild the warp from the current IMU reading (reopens the
camera)", writes the IMU's raw reading into them (`roll_offset` and the mount applied at each open); the settings
file keeps it when saved. With no IMU reading, with clips, with `tilt_correction` off or at HOST placement (the OAK4's color, C7) it logs and does
nothing.
Its callback only sets an event; the camera's thread writes the fields, closes and opens that camera only (about 8 s
on the OAK-D), the others running on: the OAK-D's thread waits on stop or Straighten in place of stop alone, the
OAK4's `_watch_frames` returns (`run`) **(seen)**. Every open builds its mesh from the fields; the OAK4's grey mesh
from them is new (it takes only the mount today) **(seen)**. Each camera's button is its own, as a shared one fires
every camera (`Field.fire`) **(seen)**; a `straighten` on white_space's and hd_trio's camera group presses each
camera's in turn, bound in each app's main. The automatic save goes, with `stored_orientation.py`, its tests, the
camera's `orientation_folder` and `data/cameras/`; the drift notice stays and says to press it. Callers:
`oakd/camera.py`, `oak4/camera.py`, every OAK settings file, white_space's and hd_trio's settings and main. Tests:
`oakd/tests` the fields written on the button only, the mesh from them, a first open at 0 and 0; `oak4/tests` the grey
mesh from them. Docs: CAMERA.md (the straightening, the drift notice), white_space CALIBRATION.md (press Straighten
after mounting, then save). Check: white_space -sim on ICK as before (Straighten does nothing on clips, the mesh from the fields); on his go,
white_space live, one camera straightened, the others running on.

C7. The OAK-D straightened on the PC (Matthias, 2026-11-27). It refuses `reprojection_placement` HOST today
(`oakd/camera.py`) **(seen)**. Becomes: at HOST its pipeline has no warp (`oakd/pipeline.py`); its raw frame goes
with its `FrameReadings` (C1) and its reprojection to the uploader, which straightens it as the OAK4's color. The
`Reprojection` carries its source size, as the OAK-D's raw frame is not the straight image's size through the mount
**(seen)**: `corrected_roi`, `straight_image`, `straight_corners` and the depth alignment read it. Tracklets are
straightened in the upload, by their frame's reprojection and mirror: the SerialUploader does it today **(seen)**,
and the BatchUploader (white_space, hd_trio) does the same for HOST cameras, written once; tracklets at DEVICE pass
through unchanged. white_space at HOST runs no camera YOLO on the unstraightened image and uses the PC detector on
the straight one, its settings choice (Matthias, 2026-11-27). No settings file changes. Tests:
`oakd/tests/test_pipeline.py` a HOST pipeline without the warp, `camera/tests` the source size, `preprocessing/tests`
the BatchUploader's tracklets straightened. Docs: CAMERA.md. Check: white_space -sim on ICK as before; on his go,
hd_trio live, one OAK-D at HOST, straight lines straight, then back.

C8. The Vimba's settings named as the OAKs' (Matthias, 2026-11-27). The Vimba keeps a set value beside a READ one
(`manual_exposure` and `exposure`, `manual_gain` and `gain`, `manual_balance_red`/`_blue` and `balance_red`/`_blue`)
where the OAKs have one READWRITE field **(seen)**. Becomes: one READWRITE `exposure` (µs), `gain` (dB),
`balance_red`, `balance_blue`; with auto on the control writes what the camera uses and its callback sends nothing,
as the OAKs' (`_on_exposure` returns under auto, `color_sensor_control.py`) **(seen)**. Callers: `vimba/settings.py`,
`vimba/control.py`, `vimba/camera.py`, smile's `Smile.json`. Tests: `vimba/tests/test_control.py`, `test_camera.py`.
Docs: CAMERA.md, SMILE.md. Check: the Vimba tests; smile's Vimba at its next start on site.

C9. Where the code breaks the camera rules (f39bc098). The warp always built is C5's and C7's; the IMU and system
logger stay, feeding the readings every rig camera reports. A camera refuses at open, naming it: a color group not
at its defaults on a mono camera, an IR group not at its defaults on a camera without IR lights (today "inert",
"ignored", `oakd/settings.py`) **(seen)**, counting the fields a person sets, never a read-back (`READWRITE`, which
white_space's mono cameras hold in `studio.json` today) **(seen)**; a mono camera at P1080 or P2160, in place of the
fall-back to P800 (white_space mono at P800, hd_trio color at P720 **(seen)**; `public.json`, `umu.json` to check).
With clips the sensor's settings have no stage: no refusal, which would stop every -sim on its live settings file,
but one open log line naming them. `clip_warp` goes: a chunk says whether its frames are straight
(`ChunkInfo.straightened`), and the replay already acts on it **(seen)**; the OAK-D warps a chunk whose `straightened`
is False, at C1's reading, and logs it; None reads as straight, the OAK-D having always straightened on the device
(Matthias, 2026-11-27). The clip-size warning keeps the sizes and drops the tracker's and pose's settings it names
(`oakd/clip_input.py`). Callers: `oakd/settings.py`, `oakd/camera.py`, `oakd/pipeline.py`, `oakd/clip_input.py`,
`oak4/camera.py`, white_space's and hd_trio's settings files (`clip_warp`). Tests: `oakd/tests` the refusals, a raw
chunk warped and a straight one not. Docs: CAMERA.md. Check: white_space -sim on ICK as before.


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
- Name a concept by its textbook word, and use that one word everywhere the concept appears
- Similar things share the noun and differ by a qualifier
- Update all affected call sites in the same change
- Use a `Protocol` for what a consumer needs from a collaborator, an `ABC` for a family of classes that share code
- A setting follows the quantity it controls, in a form that is easy to set
- Work that numpy or the GPU does faster is not done in a Python loop
- The same setting has the same name on every camera
- A setting that several cameras have is written once
- A camera's pipeline holds only the stages its settings ask for
- Prefer a PC stage for every stage a camera runs on its device, depth aside
- A camera refuses at open a setting its device cannot run
- A camera is agnostic of the stages before and after it
- `.claude/rules/pose-processing.md`, "across the crossing and an async step the latest record is held": stale, the
  async step went in D3; for the rules thread
