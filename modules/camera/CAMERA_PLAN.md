# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`,
the capture match) is read by every app and by inference, recording, tracker and render. The backends are each one
kind of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow
and smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## B. Reprojection: a level virtual camera

Today a camera's frame is straightened two ways and oriented by three INIT booleans **(seen)**. The OAK-D's warp
(`geometry/warp.py`, `warp_mesh_points`) reprojects the equidistant sensor into a cylindrical frame with the tilt
undone, on the device; hd_trio uses the keystone instead (`keystone_mesh_points`, -0.22 at tilt 0 in `studio.json`
and `umu.json`). The OAK4 straightens its color on the GPU by a homography (`tilt_correction.py`, `TiltCorrection`,
`tilt_homography`; the uploader's `warp_grid`). `CameraSettings.flip_h`, `flip_v` and `rotate90` orient the
frame: the OAK-D bakes the flips into its mesh, the other backends put all three on the frame as flags. `flip_v` is
a pure flip, so an upside-down camera's tilt and keystone run in the sensor's frame, the clip warp negates tilt and
`lens_center_y` for it where the live warp does not, and the panoramic tracker turns a flipped camera's boxes back
over (`Rig.row_roi`). Roll is modeled by nothing (CAMERA.md, The warp). `rotate90` is a transpose, a quarter turn
and a mirror **(deduction)**; the OAK-D does not build it, the OAK4 drops its tilt correction with it.

One reprojection replaces both: a camera's frame shown as a level virtual camera sees it. Its output stays the
straight image (CAMERA.md, RECORDING.md). It has three parts.

- The lens: the source is equidistant (the OAK-D's sensor, the OAK4's grey frame) or flat (the OAK4's undistorted
  color, the webcam, the Vimba).
- The orientation: the rotation from camera to level, the mount (a setting in 90° steps: 0, 90, 180, 270, the turn
  about the lens axis in the roll's direction) plus the IMU's tilt and roll with their offsets. A turn by 90° steps is
  a step of the ray map, never a transpose after it. The IMU's roll holds the mount, so the correction's roll is the
  reading less the mount, wrapped to ±180° **(deduction)**. A tilt then holds on any mount. The OAK4 follows its IMU
  live, as today. The OAK-D builds its mesh at open from the tilt and roll its IMU measured during the previous run,
  and its hand `tilt` setting stops straightening: depthai 2's Warp node takes its mesh only when the pipeline is
  built (Luxonis's Interactive Warp Mesh example rebuilds the pipeline for a new one), a tilt change on a cylinder is
  no homography, so ImageManip's live homography cannot follow it **(deduction)**, and reading the IMU before the
  camera's pipeline costs about 9 s an open (the B7 probe, 2026-11-26). It keeps reading the IMU live, and its health
  says so when the tilt or roll moves more than `TILT_STEP` from the mesh's; a reopen fixes it (Matthias,
  2026-11-26).
- The view: the virtual camera is fixed, as in textbook rectification and stabilization; the measured orientation
  moves only the map, never the frame's size. `view_tilt`, a camera setting (INIT, °), is where the virtual camera's
  window looks and sizes it once (`delivered_height`): 0 by default, as every app has today (the OAK4 sizes its grey
  frame at 0, `oak4/camera.py`; its color keeps the sensor's size, `delivered_size` **(seen)**), white_space 16°, its
  `setup.tilt` today (Matthias, 2026-11-26).
- The projection, chosen by use, not by camera: `CylindricalReprojection`, a panorama whose column is a bearing
  (white_space), with today's `frame_window` rows; or `PerspectiveReprojection`, one view with straight lines
  straight (hd_trio's square 95° view of one player per camera, deep_flow, low_flow), fitted as `tilt_homography`
  fits it. The setting is `projection` (cylindrical or perspective) (Matthias, 2026-11-26). Depth follows:
  perspective keeps z-depth along the forward axis, cylindrical the radius, the horizontal distance from the camera.

One function in `modules/camera/geometry` makes from the three the map, the source pixel each straight pixel reads,
and a per-pixel depth scale map; it maps points both ways, so boxes and keypoints follow. The reprojection is a stage
of the data pipeline, and the app places it per camera, by a camera setting, as rectification is placed in a textbook
pipeline (ROS `image_proc`, GStreamer): on the device as a device mesh (the OAK-D's Warp node, the OAK4's grey-frame
warp), or on the PC as a GPU grid in the uploader (the OAK4's color, the webcam, the Vimba). A backend only says what
its device can do: asked for a placement its hardware cannot run, such as the OAK4's color on the device (its Warp
warps grey only, Luxonis's Warp node page), it refuses at open with a clear error, no fallback. The uploader applies
the map a frame carries and passes a frame without one through, as it does with `homography` today **(seen)**.
white_space and hd_trio place it on the device, as their YOLO runs on the OAK-D and hd_trio's mirrored recordings come
from it; deep_flow and low_flow on the PC (Matthias, 2026-11-26). `mirror`, one setting, mirrors the straight image
horizontally, last, image, boxes and keypoints alike: a view choice. On the OAK-D it is the device mesh's last step,
so the OAK-D delivers and records the mirrored straight image as today (`straightened` true, no flags); on the OAK4
and the others it stays a frame flag the uploader applies, as today. Recording follows the placement, as A7 built it:
placed on the device, the video is recorded after the reprojection (`straightened` true); placed on the PC, before it
with its readings, from which the replay builds the map again. Old recordings play as now.

The settings files become (seen today, the new column by **(deduction)**: a vertical flip is the 180° mount plus the
mirror, a transpose a quarter turn plus the mirror):

| App         | Settings file          | Backend | Cameras | `flip_h` | `flip_v` | `rotate90` | Becomes                |
|-------------|------------------------|---------|---------|----------|----------|------------|------------------------|
| hd_trio     | `studio.json`          | OAK-D   | 3       | on       | off      | off        | mirror                 |
| hd_trio     | `umu.json`             | OAK-D   | 3       | off      | on       | off        | mount 180, mirror      |
| white_space | `studio.json`          | OAK-D   | 4       | on       | off      | off        | mirror                 |
| white_space | `public.json`          | OAK-D   | 4       | on       | off      | off        | mirror                 |
| deep_flow   | `studio.json`          | OAK4    | 1       | on       | off      | off        | mirror                 |
| low_flow    | `studio.json`          | OAK4    | 1       | on       | off      | off        | mirror                 |
| smile       | `Smile.json`, `camera` | Vimba   | 1       | off      | off      | on         | mount 90/270, mirror   |
| smile       | `Smile.json`, `oak4`   | OAK4    | 1       | off      | off      | off        | nothing                |
| smile       | `Smile.json`, `webcam` | webcam  | 1       | off      | off      | off        | nothing                |

smile's Vimba keeps today's image: mount 90 or 270, whichever with the mirror equals today's transpose (Matthias,
2026-11-26); the smile thread is told, and its first start on site confirms the image.

The OAK-D's `keystone` goes: a hand-tuned trapezoid on the raw sensor, no lens model, exclusive with the tilt
(`oakd/warp_mesh.py`, `build_warp_mesh`) **(seen)**, a rough stand-in for the perspective reprojection. hd_trio, its
only user, takes `PerspectiveReprojection` on the device; its look changes, its `.h5` pose data and its old
recordings (`straightened`) play as before (Matthias, 2026-11-26).

B1. The reprojection. `geometry/reprojection.py`: the ABC `Reprojection` holds the lens, the orientation, the map,
the depth scale and the points; `CylindricalReprojection` and `PerspectiveReprojection` give only their projection.
The lens (equidistant or flat, from
`source_lens` or the intrinsics), the orientation (mount, tilt, roll as one rotation), the projection (cylindrical
or perspective, and its output field); the map at any grid (a mesh or every pixel), the depth scale map, and points
to and from the straight image. numpy, at open or when the orientation moves. Its own exports in
`geometry/__init__.py`; no caller yet. Tests in `geometry/tests/`: cylindrical from an equidistant lens at mount 0
equals `warp_mesh_points`; perspective from an equidistant lens keeps a straight line straight; perspective from a
flat lens equals `tilt_homography` (through `FLIP_V`, as
`TiltCorrection` turns it); mount 180 equals both flips and mount 90 a quarter turn; a roll turns the horizon by its
angle; cylindrical from a flat lens puts a bearing on each column; the depth scale, perspective z-depth and
cylindrical radius, against a point placed in space; points there and back.

B2. The device meshes from the reprojection. The OAK-D's mesh (`oakd/warp_mesh.py`: `build_warp_mesh`,
`clip_warp_mesh`, `_points`) and the OAK4's grey-frame warp (`oak4/pipeline.py`, `add_warp`) take the B1 function,
from equidistant, cylindrical as today, today's flips on the output as now; `warp_mesh_points` and `_project_grid`
go from `warp.py`, `frame_coverage` and `coverage_summary` read the map (`geometry/mount.py`, `frame_summary`). The
keystone stays until B8. Callers:
`geometry/__init__.py`, `modules/camera/__init__.py`, `tracker/tests/test_panoramic_tracker.py` (builds a mesh),
`geometry/tests/test_lens_image.py`, `test_warp_mesh.py`, `oakd/tests/test_warp_mesh.py`, `test_pipeline.py`. Docs:
CAMERA.md (The warp: the reprojection, its names), white_space CALIBRATION.md
(`warp_mesh_points`). Check: the meshes equal today's to 0.01 px for white_space's settings files, live and clip.

B3. The uploader takes the map. `CameraFrame.homography` becomes the frame's reprojection (`frame.py`), and
`TiltCorrection` the holder of a camera's current one, rebuilt when the tilt moves `TILT_STEP`, perspective from the
flat lens (`tilt_correction.py`; `TiltCorrectionSettings` stays the tilt's `enabled` and `offset`); `oak4/camera.py`
(`_homography`, `tilt_correction`), `replay/camera.py` (`_update_tilt`). The uploader samples the map's grid in
place of the inverse homography, its kernel and its torch path (`image_upload.py`: `SOURCE`'s `inverse`,
`_warp_grids`, `_grids`; `warp_grid` goes). Depth keeps today's one pass: each depth point is splatted forward
into the straight image, nearest kept (`depth_align.py`'s splat and resolve **(seen)**), through the map's forward
direction (B1's points to the straight image) in place of the homography, its z times the depth scale of the same
ray (`depth_align.py`, `shaders/depth_align.py`, `shaders/depth_align.comp`: the homography uniform becomes the
map); no second pass, no resample of aligned depth **(deduction: one resample loses detail, a backward read leaves
holes)**. Boxes and
keypoints move by the map's points (`tracklet.py`, `straightened_tracklets`; `corrected_roi` and
`corrected_keypoints`, the box round its moved edge points). `rotate90` and the flips stay flags after it. Tests:
`test_tilt_correction.py`, `test_tilt_homography.py` (to B1's tests), `oak4/tests/test_frame_flags.py`,
`test_host_frame.py`, `camera/tests/test_tracklet.py`, `inference/preprocessing/tests/test_serial_uploader.py`,
`test_depth_align.py`, `recording/tests/test_round_trip.py`. Scripts: `gpu_input_timing.py`,
`depth_align_check.py`. Docs: CAMERA.md (The tilt correction), OAK4.md (Tilt correction, the depth's alignment),
`inference/preprocessing/source.py`'s docstring. Check: deep_flow and low_flow -sim look the same, color and depth;
the GPU upload's time against today's (`gpu_input_timing.py`).

B4. The mount and the mirror in the contract and the backends. `mount` (INIT, 0, 90, 180, 270) and `mirror`
(INIT) replace `flip_h`, `flip_v` and `rotate90` in `CameraSettings` (`settings.py`); `VimbaCameraSettings`' live
`flip_h` and `flip_v` become a live `mirror` (`vimba/settings.py`). The mount enters the orientation, the mirror the
output's last step: `MountConfig` (`geometry/mount.py`), the OAK-D (`oakd/camera.py`: the `rotate90` warning and its
tracker comment go; `oakd/settings.py`), the OAK4 (`oak4/camera.py`: `rotate90`, `flip_h_on_host`,
`flip_v_on_host`, the tilt refused with `rotate90`; `oak4/pipeline.py`: `PipelineOutputs`' two flips become
`mirror_on_host`, `add_warp`), the webcam and the Vimba (`webcam/camera.py`, `vimba/camera.py`, their map built at
open from the mount). One rule for the OAK-D's live and clip warp: a clip is the sensor through the mount and mirror
it was shot with, so `clip_warp_mesh` is the live map read through that, and its negation of tilt and
`lens_center_y` goes **(deduction)**. Until B8 the keystone takes mount 0 or 180 and the mirror
(`keystone_mesh_points`), so umu's mesh is today's; a quarter-turn mount with a keystone refuses at open.
`CameraFrame` keeps `mirror` in place of `flip_h`; `rotate90` and `flip_v` go (`frame.py`: `oriented_image`,
`_oriented`, `oriented_corners` become `straight_image`, `_straight`, `straight_corners` at every call site and
apply the map and the mirror, the map exact for a mount alone; `apps/smile/main.py`,
`apps/smile/face/face_finder.py`). `geometry/flips.py` keeps the mirror of a box and keypoints, the rest goes
(`flip_v_roi`, `flip_v_keypoints`, `rotate90_roi`, `rotate90_keypoints`; `geometry/__init__.py`,
`modules/camera/__init__.py`), `straightened_tracklets` takes the map and the mirror. The uploader: the kernel's
stack, `upright` and its `rotate90` stacks (`image_upload.py`, `batch_uploader.py`, keyed by output size), the
straightening it notes and its depth refusal of `rotate90` and `flip_v` (`serial_uploader.py`), the depth's `flip_h`
becomes `mirror` (`depth_align.py`, `shaders/depth_align.py`, `depth_align.comp`). The settings files as in the
table. Tests: `camera/tests/test_frame.py`, `test_tracklet.py`, `geometry/tests/test_keystone.py`,
`test_warp_mesh.py`, `oakd/tests/test_warp_mesh.py`, `test_pipeline.py`, `test_camera_pipeline.py`,
`oak4/tests/test_frame_flags.py`, `test_host_frame.py`, `vimba/tests/test_camera.py`, `webcam/tests/test_camera.py`,
`inference/preprocessing/tests/test_serial_uploader.py`, `test_depth_align.py`, `apps/smile/cam/tests/test_camera.py`.
Scripts: `oak4_probe.py` (`--flip-h` becomes `--mirror`), `gl_image_check.py`, `gpu_input_timing.py`,
`depth_align_check.py`. Docs: CAMERA.md (the straight image, the mount, raw clips, the Vimba), OAK4.md (the color's
flips, `rotate90`), white_space CALIBRATION.md (`flip_h` on every camera), smile README.md and SMILE.md (`rotate90`,
the flips). Check: the warp and keystone meshes of every OAK-D settings file equal today's; a live and a clip warp
at mount 180 with a tilt land on the same pixels; smile's Vimba frame and portrait as today's transpose, a unit
test here and its first start on site.

B5. The mount and the mirror in recording and replay. `ChunkInfo.mirror` replaces `flip_h`; `rotate90` and
`flip_v` are no longer written (`recording/chunk.py`, `recorder.py`); `replay/camera.py` builds the map from the
recorded readings and the app's mount; an old chunk's `flip_h` reads as the mirror, its `rotate90` gives way to the
mount (smile's, recorded with it on). Tests: `recording/tests/test_mp4.py`, `test_recorder.py`,
`test_recording_join.py`, `test_round_trip.py`; a chunk with the old flags playing as before. Docs: RECORDING.md
(What is recorded, the chunk table, the old layouts, the replay camera). Check: hd_trio -sim on a umu and a studio
recording, and deep_flow -sim, look as before.

B6. The tracker without a flip, the straight image being upright: `Rig`'s `flip_v` and `row_roi`
(`tracker/panoramic/rig.py`), `PanoramicTracker`'s `flip_v` (`panoramic_tracker.py`), the list
`apps/white_space/main.py` passes; `frame_window.py`'s "un-flipped" rows. Comments: `apps/hd_trio/main.py`,
`apps/white_space/main.py` ("its warp straightens and flips"). Tests: `tracker/tests/test_panoramic_tracker.py`
(`test_a_flipped_camera_reads_the_same_elevation`, `test_a_flip_v_per_camera` become an upside-down camera's),
`render/modules/tracker/panoramic/tests/test_marks.py`. Docs: TRACKER.md (the row model's flip), CAMERA.md (the frame
window's `flip_v` row). Check: the tracker test, an upside-down camera's players where an upright camera's are;
white_space -sim on its ICK recording finds its players.

B7. The roll and the OAK-D's IMU. The orientation takes the IMU's tilt and roll less the mount and the offsets
(`roll_offset`, the tilt's `offset`), where the backend reads them: the OAK4 live (`oak4/camera.py`, the map rebuilt
when the tilt or roll moves `TILT_STEP`), the replay from the recording, the OAK-D at open from its last run's
reading (`oakd/camera.py`). The OAK-D keeps its latest IMU tilt and roll while running and stores them per
`device_id` where they survive a restart without a hand save of the settings file (which is saved only by hand, and
`BaseSettings` stay pure data): a small calibration file per device, `data/cameras/<device_id>.json`, which the
camera writes when the reading moves `TILT_STEP` from the stored one and reads at open **(deduction)**. On a camera's
first open, nothing stored, the mesh takes `view_tilt` and roll 0. The OAK-D's hand `tilt` becomes `view_tilt` (`oakd/settings.py`, `MountConfig`,
`delivered_height`, `frame_window`, whose rows are then the virtual camera's elevations, read by the tracker through
`rig.set_window` and white_space's `pipeline.window`; white_space's `setup.tilt` and the code that hands it to each
camera, its settings files), and `expected_tilt` (`oakd/settings.py`) goes from the health check, which now says when
the live tilt or roll is more than `TILT_STEP` from the mesh's. A raw clip, run without the IMU, is warped at
`view_tilt` and roll 0, as a first open: its mesh is built at open, before the player hands a frame and its
readings, and the OAK-D's frames carry no readings to record (`oakd/camera.py`, `_emit_frame`) **(seen)**
(`clip_warp`, `clip_warp_mesh`; its description loses "tilt 0 only"). The `mount` health check against the roll the correction takes
(CAMERA.md, its table: "the warp has no roll term" goes). The roll is in (Matthias, 2026-11-26): a term of the one
map, so no second resample; it makes a panorama column a true bearing and players upright. Its cost: at the fixed
frame size a rolled camera's corners can fall outside the sensor, small empty wedges **(deduction, not measured)**; a
wrong reading tilts the image, which the health check and `roll_offset` catch. Tests: B1's roll test through
`TiltCorrection`; the drift notice from a reading. Docs: CAMERA.md (The warp, the IMU's tilt and roll, the drift
notice, `view_tilt`), white_space CALIBRATION.md (the tilt). Check: white_space's frame sizes as today; each camera's
roll and its corners; deep_flow -sim, its horizon level, a visible change; on his go, white_space live, each OAK-D's
IMU tilt against the hand tilt its settings file holds today.

B8. The projection and placement settings, cylindrical in the uploader, and the keystone out. `projection`
(cylindrical or perspective) picks the map: white_space's files cylindrical, hd_trio's, deep_flow's and low_flow's
perspective; the OAK-D's mesh builds perspective too (`oakd/warp_mesh.py`), hd_trio's square 95° window from
`frame_size` with `square` and the square detector as today. `reprojection_placement` (`device` or `host`) places the
stage; each backend refuses at open a placement its device cannot run, with an error that names it; white_space's and
hd_trio's files on the device, deep_flow's and low_flow's on the PC. The keystone goes: `keystone_mesh_points`
(`warp.py`), `KEYSTONE_MESH_W`, `KEYSTONE_MESH_H` and its branch of `build_warp_mesh` (`oakd/warp_mesh.py`),
`keystone` in `MountConfig` and the OAK-D's settings, its exports, its key in hd_trio's `studio.json` and `umu.json`,
`geometry/tests/test_keystone.py`, the quarter-turn refusal of B4. The uploader builds cylindrical from a flat lens,
as B1 does; its depth is the radius. Tests: the uploader on a cylindrical map; an `oak4` test: its color placed on the
device refuses at open with the error. Docs: CAMERA.md (Tilt or keystone goes, the two settings), OAK4.md. Check:
deep_flow -sim set to cylindrical, a column a bearing and vertical lines vertical, then back to perspective; hd_trio
-sim on a umu and a studio recording plays as before (straightened); on his go, hd_trio live, one OAK-D, straight
lines straight.

Check for the topic: the full suite, pyright clean in both venvs.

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
- `.claude/rules/pose-processing.md`, "across the crossing and an async step the latest record is held": stale, the
  async step went in D3; for the rules thread
