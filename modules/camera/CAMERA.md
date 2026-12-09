# The camera package

What `modules/camera` is and why it works as it does. Recording and playback have their own document
([RECORDING.md](../recording/RECORDING.md)), the OAK4 its own ([OAK4.md](oak4/OAK4.md)).

## What it is for

One job: hand an app a camera. That is three things.

| Part         | What                                                                                     |
|--------------|------------------------------------------------------------------------------------------|
| the contract | `CameraSource`, and what it hands over: `CameraFrame`, `CameraTracklets`                 |
| the devices  | a backend per device: `oakd`, `oak4`, `vimba`, `webcam`                                   |
| the geometry | what the frame's pixels mean: the sensor modes, the lens, the tilt, the depth's alignment |

## The contract

- A camera's callbacks are a `utils.Broadcast`: they run on the backend's own thread in registration order, a
  callback can be registered at any time, and one that raises is logged while the others still run. An OAK hands
  over no frame or tracklet after `stop()`.
- A frame or tracklet message is stamped once, at hand-over, with its capture where the backend knows it (the end
  of the exposure, oak4; the device's timestamp on depthai's clock, oak), else its arrival, on `perf_counter`; where
  the two differ it also carries its arrival, so its latency needs no clock read downstream. The parts of one
  capture (the video frame, its depth, its tracklets) carry one stamp, so a reader pairs them by equal stamps
  (`utils.CaptureStream`). A depth frame's `confidence`
  rides on it, on the depth's own view, never as a frame of its own; every depth frame has one, and the uploader and
  the recorder drop one without.
- A camera that runs a pose model hands on two messages of a frame, each on its own: its tracklets, the boxes with
  their slots (`CameraTracklets`), and its poses, each slot's points and the box of its crop (`CameraPoses`), one for
  every frame, empty with nobody in it, in the straight image. A frame whose poses were lost is handed on as missing.
  One whose detector finds masks hands on a third, the frame's mask with each pixel the slot of the player it shows
  (`CameraMasks`), one for each frame the detector ran on.
- Every output says which of two spaces it is in (`straightened`, required): the image as the sensor took it, through its
  lens correction, or the straight image, straightened and mirrored. The way between them, the `reprojection` and then the
  mirror, stays on the frame, found by the capture's stamp, so a straight frame carries neither (`CameraFrame` refuses
  both); what a model finds is marked as the model saw the frame. A depth is on its own camera's view, which its
  `DepthAlignment` takes to the first space, and is never marked straight; a crop's points are put into the frame on the
  camera. On the PC one rule holds for all: what is marked passes, the rest is straightened by its frame's way and marked,
  the images and the depth in their GPU passes, the rest in `TrackletStraightening`; unmarked and before its camera's first
  frame it goes on empty and counted.
- A camera hands its frames and its models' boxes and points as delivered: the uploader straightens them on the
  GPU by the frame's `reprojection`, its rotation among it, then mirrors them by `mirror`, in that order, into the
  straight image the models see, where tracklets and poses live from then on and are recorded
  ([RECORDING.md](../recording/RECORDING.md#what-is-recorded)); an OAK-D's frames and boxes at `CAMERA` are straight as
  delivered (no `reprojection`, no mirror, `straightened`); an OAK4's color frame never is, and its boxes and points are
  straight, found in its models' straightened copy. Off the GPU `straight_image` applies the reprojection and the mirror in
  the frame's own layout (NV12's luma as a plain array, its chroma as one pixel a pair), a rotation alone as an exact
  turn of the pixels, `bgr_frame` converts an NV12 frame (the OAK4's color) to BGR, and `straight_corners` gives a
  drawing the same reprojection and mirror. One
  `reprojection` object stands for one correction, so a consumer keeps what it derives from it until the object
  changes. A frame's `imu` and `intrinsics` are what a recording needs to redo the correction. Both OAKs' frames
  carry the IMU's latest tilt and roll, its zero offset off (`imu`, an `ImuReading`), and their own exposure and ISO
  (`sensor`, a `SensorReading`), recorded together as the `camera` track; a fed frame carries the recorded frame it was made from (`source_frame`).
- The tracklet callback gets every message, an empty one too: no player is a tick as well; a camera without a
  detector never calls it. A consumer reads the tracklets as the latest value. An OAK's detector skips the
  frames it has no time for. The tracker's rate is the perception's, not the camera's.
- `connected` says whether the device is open now: a backend that keeps looking for its device (Vimba, both OAKs) is started
  without one and connects when it is there.
- An OAK takes `CameraSettings` whole, the camera's own status, and each of its parts' groups as its own argument;
  an app's camera class extends `CameraSettings` with the groups its cameras use, in the order `device`, `imu`,
  `sensor`, `ir_lights`, `depth`, `reprojection`, `warp`. The Vimba's and the webcam's extend `SourceSettings`.
  `CameraSettings` adds the rate the camera is asked for, `requested_fps`. A backend whose device takes a field live
  redeclares it without `Field.INIT`; the panel shows the backend's fields first.
- How a camera turns and mirrors its straight image is its own: an OAK's in its reprojection group, which its app's
  camera class declares as `reprojection` (`Oak4ReprojectionSettings`; `OakReprojectionSettings`, with the delivered
  rows `frame_height` and `reprojection_placement`), the Vimba's and the webcam's as their own fields. `rotation` is the
  camera's turn about its lens axis (0, 90, 180 or 270°, in the roll's direction), and `mirror` the straight image
  mirrored left to right, last; a view choice. The rotation
  is a part of the reprojection's orientation, never a transpose after it: a quarter turn swaps the straight image's
  sides and its lens's focals (`rotated_size`), and a rotation alone turns the pixels exactly: about the camera's lens
  (`PerspectiveReprojection.fitted`, by `TiltCorrection`), or, where the lens is not known, as pixels with no lens and
  so no field (`rotation_reprojection`, `has_lens` False). Rotation 180 with the mirror
  is a flip top to bottom, rotation 90 with the mirror a transpose. The OAK-D bakes both into its warp; the OAK4 with a pipeline
  its color into its models' color warp; the OAK4's color frame, the webcam
  and the Vimba carry the rotation in the frame's reprojection and the mirror as its flag.
- The projection picks the straight image by use, not by camera, so it is no setting: the app hands it to its OAK's
  `Camera` (`projection`, its `main`'s `PROJECTION`), `CYLINDRICAL`, a panorama whose column is a bearing
  (white_space, with the strip width `fov`), or `PERSPECTIVE`, one view with straight lines straight (hd_trio, and
  deep_flow and low_flow by the OAK4's default).
  The reprojection is a stage of the data pipeline, on the camera or on the PC: on the camera the camera's own mesh
  (the OAK-D's warp at `CAMERA`, [The OAK-D](#the-oak-d)) or homography (the OAK4's models' copy, whenever
  it has models, [OAK4.md](oak4/OAK4.md#the-color-warp)), on the PC the uploader's GPU grid (the OAK-D's frames at
  `PC`, the OAK4's color frame, the webcam, the Vimba); so the models see the straight image on either side.
  deep_flow's depth is aligned on the PC.
  A reprojection carries its source's size (`Reprojection.source_size`), as the OAK-D's raw
  frame is not its straight image's size through the rotation; the boxes, the image and the depth are moved by it.
  Tracklets are straightened in the upload, by the reprojection and mirror of the frame they were found in
  (`TrackletStraightening`, the SerialUploader's and the BatchUploader's alike); a camera that straightens on the
  device hands them on marked straight. Recording follows the
  placement ([RECORDING.md](../recording/RECORDING.md#what-is-recorded)). A backend refuses at open, with an error that
  names it, a reprojection it cannot run: the OAK4's models not on a panorama (`check_projection`), and the PC builds
  no map from an equidistant lens. A camera without a lens and an IMU (the webcam, the Vimba) has its rotation alone.
- No consumer reads a camera's readings: they are for setting the rig up. Each part of a camera carries its
  own, `Field.DISPLAY`, in its own group: the camera its `health` and `running` (`SourceSettings`, which `CameraSettings`
  extends); each stream its `health`, `fps` and `latency` (`StreamSettings`, which the sensor's and the depth's groups
  extend); the IMU its `health`, `tilt_measured` and `roll_measured` (`ImuSettings`, the `imu` group its app's camera class
  declares); an OAK its `cpu`, `memory`, `temperature` and `link_used` in its device group, which its app's
  camera class declares as `device` beside the `device_id` to open (`Oak4DeviceSettings`, with the OAK4's `link` and its
  `health`; `OakDeviceSettings`). Each part has one writer, built by its backend for the parts it has: a `StreamMeter`
  per stream, the `ImuReadout`, the OAK4's `Oak4DeviceReadout`, the OAK-D's camera itself; the system logger
  (`oak_device.add_system_logger`, once a second) gives the OAK-D's two Leon CPUs' average, the OAK4's CPU, and the DDR
  memory and temperature both read alike (`system_readings`); the OAK4's figures are in
  [OAK4.md](oak4/OAK4.md#camera-load). `link_used` is the OAK4's USB or Ethernet, the OAK-D's USB speed
  (`getUsbSpeed`), and all four go back to 0 and empty when the camera closes. One stream of several cameras that
  share a group shows the worst camera's, by verdict then rate (`update_readout`), so a camera that falls behind is
  not averaged away. Vimba and the webcam stamp a frame with its arrival, so their latency is NaN. A meter's
  latencies and the intervals of its stamps are also timers of the timing session
  ([UTILS.md](../utils/UTILS.md#latency-and-the-timing-session)). A replay writes a
  played recording's values through the same writers into the app's camera's groups, smile's into its own
  `ReplayCameraSettings`. An angle is NaN until it is measured. The camera asks its streams for `requested_fps`, so
  each stream's measured rate is `fps` in its own group.

## The sensor mode and the frame's size

One setting, the sensor mode (`resolution`, `CameraResolution`), sets every width, height, aspect and buffer size
in the pipeline and the render, with the rotation. It is a setting and not a constant because everything
frame-relative in a settings file is tuned against one frame, and a constant in code with its dependants in a settings file is
two sources that can disagree; it also lets a recording play right: a clip shot at 720 rows runs through an 800-row
pipeline with `vfov`, the distance and the panorama all wrong, and a playback settings file saying `P720` fixes them at
once. Nothing downstream restates a frame dimension as a literal. It is `CameraResolution`, not `Resolution`,
because `modules/pose` has a `resolution` of its own and the apps import both.

| Mode    | Size        | Sensors                                                |
|---------|-------------|--------------------------------------------------------|
| `P720`  | 1280 x 720  | both                                                   |
| `P800`  | 1280 x 800  | both; the OV9282 W's full readout                      |
| `P1080` | 1920 x 1072 | color only; 1080 cropped to the warp's alignment of 16 |
| `P2160` | 3840 x 2160 | color only, the 4K mode; on the OAK4 USB only           |

Both sensors have `THE_720_P` and `THE_800_P` in depthai 2.30, which lets one label span them; mono also has 400,
480 and 1200 rows (the last for AR0234-class sensors) and color modes above 4K, none offered until something needs
them. A mono camera refuses `P1080` and `P2160` at open, naming them (`require_resolution`).

A `PERSPECTIVE` frame is the unit's own lens with its distortion out: at the lens's focal, its center looking at the
tilt the warp undoes (`warp_window`), where the sensor looks, so the sensor covers its center column at any tilt and
a level camera's horizon is the center row; `fov` is not in it. A unit
without a factory lens hands its frame on as it is, and its open logs an error (`missing_lens_report`).

A `CYLINDRICAL` frame is a virtual camera of its own: its field (`fov`), where it looks (`view_tilt`, both handed to
the OAK-D's constructor by the app, fixed structure of its installation) and its rows
(`frame_height`, the OAK-D's reprojection group's, shared from an app's camera group; 0 the sensor mode's rows) are set, and each unit's own lens
only says where an output pixel reads the sensor ([the lens](#the-lens)). Its rows are tangents of elevation
([the rows](#the-rows)), which spend rows at the top, so a tilted camera's full reach needs more rows than the
sensor has. `full_frame_height` gives the rows a lens needs: at `P800` and `view_tilt` 16, 1104 for the nominal
lens and 1136 to 1168 for the four White Space units, which run at 1152 **(deduction from the geometry: the two
units at 1168 lose at most 16 rows at the frame's edge)**. A height that changes changes the recordings' frame
size, so it is set once for an installation.

Not derived from the mode, and re-tuned on the rig with it, because they are set by eye against the frame (P800 to
P720 scales them by 800/720 = 1.111): `tracker.height_filter` (a fraction of the frame's height) and
`tracker.foot_offset` (the detector's pad measures in pixels). `tracker.seam.*` is in degrees and fractions of a height,
and the vertical field and the panorama's row derive their own, so neither is in that list.

## The lens

Every figure below is for the sensor's full readout, true only in the mode that reads every line: a field paired
with another mode is wrong.

| Device      | Sensor                 | Native      | DFOV | HFOV | VFOV |
|-------------|------------------------|-------------|------|------|------|
| OAK-D Pro W | OV9282 mono pair       | 1280 x 800  | 150  | 127  | 79.5 |
| OAK-D Pro W | IMX378 color (stock)   | 4056 x 3040 | 120  | 95   | 72   |
| OAK-D Pro W | OV9782 color (upgrade) | 1280 x 800  | 150  | 127  | 79.5 |
| OAK-1 W     | IMX378 color           | 4056 x 3040 | 120  | 95   | 72   |
| OAK-1 W     | OV9782 color           | 1280 x 800  | 150  | 127  | 79.5 |

From [OAK-D Pro W](https://docs.luxonis.com/hardware/products/OAK-D%20Pro%20W) and
[OAK-1 W](https://docs.luxonis.com/hardware/products/OAK-1%20W); `log_connected_sensors` logs the sensor behind each
socket at open.

`fov` is the field a cylindrical frame spans, the strip width the app hands its camera, a contract the tracker builds on (`cam_fov`, the overlaps, a column's
azimuth). The lens is what the sensor sees, and it is not `fov`. The four White Space units' factory calibrations
(mono CAM_B, 1280 x 800) are equidistant to 0.5 % out to 75° off axis, at 565 to 575 px/rad where `fov = 127`
implies 577.5, with the optical center 5 to 24 px left of and about 10 px below the frame's center:

| Unit          | Focal px/rad | cx    | cy    | Field across 1280 px |
|---------------|--------------|-------|-------|----------------------|
| ...F124D9D600 | 575.4        | 615.2 | 409.9 | 127.8                |
| ...110AD3D200 | 567.2        | 634.3 | 407.6 | 128.8                |
| ...31DDD2D200 | 566.7        | 632.6 | 411.7 | 128.7                |
| ...1136D1D200 | 565.0        | 634.5 | 410.3 | 129.6                |

The lens taken as `fov` reads bearings about 1° short toward the seams and puts the horizon 10 px (1°) too high, a
meter of distance at 5 m, and one mean lens for all units leaves the outlier 1.4° off at its azimuth zero. So each
OAK's warp takes its own lens (focal, cx, cy) from its factory calibration at each open (`read_lens_calibration`,
`MountConfig.lens`), before its pipeline is built: the OAK-D opens its device first, then builds and starts its
pipeline on it. The open log shows the unit's field and center offset (`lens_report`); without a calibration a
cylindrical warp takes the nominal lens, `fov` across the sensor from its center. A raw clip is warped with the
playing device's lens, as no clip stores its own. A strip's `fov` must not exceed the lens's field, or the edge
columns read outside the sensor and go black; `build_warp_mesh` warns.

`degrees_per_pixel` takes the width of the un-cropped frame, because `fov` is quoted for it: a later crop (the
square crop, the 1080 to 1072 trim) removes pixels without changing the scale.

## The rows

The rows are cylindrical: `horizon_px - row = focal * tan(elevation)`, with the columns' `focal`, so the frame is
locally a level pinhole camera panned to each column's bearing. That keeps a body's proportions true at any height,
for the pose model, which was trained on pinhole photographs; rows linear in elevation shrink a meter at 40°
elevation by 41 % and at 55° by 67 % against eye level.

The window is the virtual camera's: `view_tilt` (°) is where it looks, and the measured orientation moves
only the map, never the window or the frame's size. It is pinned at the bottom: the last row is the sensor's lowest
reach on the center column of a camera aimed at `view_tilt`, and the rows run up from there, because the feet are
what the tilt rule pins (the distance reads off the feet) and the tangent spends rows at the top: 800 rows at
`view_tilt` 16 reach 43°, 1152 rows the sensor's own 57°. The horizon may lie outside
the frame. Rows are tangents, so `(row - horizon_row) * k` is never an angle: a consumer turns a row into an
elevation through `FrameWindow`. The rows are upright at any rotation: the rotation turns the sensor in the warp.

## The warp

The lenses are equidistant: a pixel's distance from the optical center is proportional to its angle off the axis.
In that projection a column is one azimuth only on the horizontal center line; off it a vertical pole bows toward
the center, so a standing player's box center reads short of the bearing: 5° at 45° bearing 1.35 m out, 8° at the
seam. No correction on x alone fixes that. So the warp reads each output pixel as a bearing (the column) and a
tangent of elevation (the row), undoes the camera's tilt and roll, and reprojects into the equidistant source: every
column is one azimuth at every height, every row one elevation at every column, and a player stands upright.

The warp is a reprojection (`geometry/reprojection.py`): a camera's frame shown as a level virtual camera sees it,
from three parts. The lens is the source's projection, equidistant (`EquidistantLens`, `source_lens`'s three
numbers) or flat (`FlatLens`, 3x3 intrinsics). The orientation is the camera's turn from level, its quarter turn (`rotation`), tilt and
roll as one rotation (`camera_rotation`), the tilt and roll its IMU's ([the IMU readout](#the-imu-readout)). The
IMU's roll holds the quarter turn, so the roll the map undoes is the reading less `rotation`, wrapped to ±180°
(`correction_roll`); a tilt then holds at any rotation. The projection is the virtual camera's: `CylindricalReprojection`, a
column a bearing and a row a tangent of elevation (`FrameWindow`), its depth the radius, the horizontal distance
from the camera; or `PerspectiveReprojection`, one level view with straight lines straight, its depth the z-depth
along the level forward axis. A `Reprojection` gives the map, the source pixel each straight pixel reads, at any
grid, a mesh or every pixel; the depth scale, a straight pixel's depth over the source's z-depth of the same point;
and points both ways. `warp_reprojection` is the OAK's warp as one, from equidistant in the camera's `projection`:
cylindrical, or perspective at the lens's focal centered on the tilt it undoes; its rows are `warp_window`'s, which
the open log's frame line reads too; `warp_mesh` is its mesh, the mirror on the output.

It is not a homography: a pinhole lens uses the tangent on both axes, which makes a tilted view a trapezoid with
straight edges, but on an equidistant lens a tilt bends straight lines: at 15° on a 127° frame the center of a row
moves 151 px and its ends 74 px, a 77 px bow. The warp node interpolates linearly between mesh points, so 2 columns
express only a straight source line per row, the homography's family; about 16 is already sub-pixel, and 32 x 32
differs from 64 x 64 by under 0.3 px at 30°. The error grows with the frame's width and falls with the square of the
mesh count, so 32 holds 0.23 px on a 4056 px frame.

Where the sensor did not look, the output is black: the sensor is a rectangle in the lens's projection and not in
bearing and elevation. With the window pinned at the bottom, the center column is covered top to bottom and the
top goes black toward the sides in an arch, because a sideways ray turned about the horizontal axis rises by less
than the tilt. `frame_coverage` gives the covered rows per column, what the tracker and the panorama judge a raised
arm near a seam against; a column at the very edge of the field can lose a pixel near the horizon where the lens's
reach falls short of a strip's `fov`, which `lens_reach_report` gives the open log. A roll turns the sensor's rectangle, so a
rolled camera's corners can fall outside the sensor: small wedges without picture **(deduction, not measured)**,
which the open log's covered rows show. The fixed point is the lens's center: the center column at the row of
elevation `tilt` reads `(cx, cy)`, so at tilt 0 the warp is not the identity but the equidistant to cylindrical
reprojection.

## The IMU readout

Every camera constant is measured with a tape (the camera's radius, the lens's height) or read off a datasheet
(`fov`), except the camera's tilt and roll, a hand adjustment on a tripod head. The IMU measures both, and the
reprojection undoes them, so the straight image is level whatever the tripod: a rolled camera would tilt the
horizon, which in the panorama looks exactly like a wrong tilt. A few hertz is enough, every value may be missing
(the camera's rotation alone then), and a wrong reading tilts the image, which the IMU's zero offset and the cameras'
health catch.

`orientation_from_gravity` is separable: pure tilt gives roll 0 and pure roll tilt 0 at any size, so a mount error is
put on one axis. The IMU's vector reaches the camera's frame through the rotation of the device's IMU-to-camera
calibration (a missing matrix passes the vector as it is, right where the frames agree) and the board's mounting
turn about the optical axis (`IMU_BOARD_ROLL`; turning by the angle maps a roll φ to φ minus the angle). The turn is
measured: a quarter turn on the OAK-D, a half turn on the OAK4, where an upright OAK4 Pro W read a roll of −178.6°
with it at 0. Since depthai 3.6.1 the OAK4's `ACCELEROMETER_RAW` is in the IMU's own frame, the one
`getImuToCameraExtrinsics` describes. `ImuReadout` does this for both OAK backends and the replay: each sample into
the camera's frame (`oak_device.accelerometer_samples`), an exponential average (`IMU_SMOOTHING`) at `IMU_RATE_HZ`,
since a tripod does not move and one sample is mostly noise. It holds the raw tilt and roll, which Straighten's
calibration takes, and the measured ones, less the IMU's zero offset, each pair set as one; the measured go into the
`imu` group, and the frame's tilt and roll, the correction and the mount check take them, so the correction takes
tilt and roll from the same side. A fed recording's and a replay's are held as recorded (`hold`). Each backend passes
its `IMU_BOARD_ROLL`, and the zero offset at each update.

**The IMU's zero offset.** A unit's IMU need not read 0 and 0 when its camera is level. The rig camera's `imu` group
holds what it reads then, `zero_tilt` and `zero_roll` (°, typed in; `ImuSettings`), and both OAKs take it off the
IMU readout's reading, live, and off the device warp's calibration at each open (`device_warp_orientation`). It is 0
and 0 until set. It is per unit, not the installation's: `view_tilt` is where all cameras look, the zero offset what
one unit's sensor is off. A played recording's tilt and roll were recorded with it off, so the replay's group
(`ImuReadoutSettings`) has none.

## The tilt correction

A tilt and a roll are rotations about the camera, so where a pixel lands does not depend on its distance: one
reprojection straightens a frame, the depth aligned to it and its boxes and keypoints. `TiltCorrection` holds it,
from the frame's flat lens, so an undistorted frame, for the IMU's tilt past `view_tilt` and its roll less the
rotation; its `reading` is the (tilt, roll) it was made for, which the camera measures its mount against
([The cameras' health](#the-cameras-health)). `view_tilt` is fixed structure an app hands by constructor, 0 when not
given: only a panorama looks somewhere set, so only white_space hands one. Every rig camera has `tilt_correction` in
its reprojection group, fixed at the start; off, the view is at `view_tilt` with roll 0 and nothing is corrected. The
OAK-D's warp undoes its IMU's tilt and looks, as a panorama, at `view_tilt`, in perspective where the camera looks
([the warp](#the-warp)); the OAK4's color is turned by its tilt less `view_tilt`. In `PERSPECTIVE` it is a `PerspectiveReprojection.fitted`: the picture scaled
so its height fills the frame's and centered across it, tilt 0 the identity. In `CYLINDRICAL` it is a panorama at
the lens's focal, its center row where the camera looks (`cylindrical_view`), its depth the radius. Its depth scale
turns a distance along the tilted axis into the one the straight image keeps. Boxes and keypoints move by the map's
points, a box to the box round its moved edge points (`corrected_roi`, `corrected_keypoints`). The uploader reads the
map at a mesh of nodes 8 px apart, in homogeneous uv, so a perspective of a flat frame comes out exact between the
nodes, as a homography does, and a cylinder within 0.05 px (`perception/upload/map_mesh.py`). The tilt or the roll must move `TILT_STEP`
(0.25°) before the frames are straightened anew: the reading is noisy, and a picture that followed it would shimmer. How the OAK4 uses it is in [OAK4.md](oak4/OAK4.md#tilt-correction).

## The depth's alignment

Depth comes from a stereo camera a few centimeters beside the video camera, so a point lands in the video frame
shifted by an amount that depends on its distance. The GPU moves each depth pixel there and keeps the nearest where
two land on one pixel; the background a near object uncovers stays empty, because the depth camera never saw it.

## Depth in a recording

The camera records its tracks itself (`track_codec.py`, `CameraTrackCodec`, `TrackletTrackCodec` and `MasksTrackCodec`): what a track
holds is in [RECORDING.md](../recording/RECORDING.md#the-tracks). Depth is a 12-bit gray picture, lossy at the encoder's own quality
(QP 26), on the iGPU, the only hardware path past 8 bits, so recording depth costs the installation
nothing. Millimeters go into 12-bit codes in 3 mm steps (`DEPTH_STEP_MM`, `depth_codes`), 12 m full scale; the step is
the depth header's `step`, so a reader turns a code into millimeters as code × step (`codes_depth`). A code under
100 mm (`NO_DEPTH_MM`) reads as no depth: the codec leaves up to 12 mm where there was none, and nothing real is that
close. Lossy but close: on a synthetic hard-edged frame the largest error was 24 mm, and frame-to-frame noise grew
from 8.6 to 9.0 mm **(measured)**. On DeepMeasurement (2026-12-08) depth at QP 30 is 13.2 mm rms off its QP 10,
against the sensor's own 14.6 mm frame to frame, and deep_flow's motion gives the same z at QP 10, 18, 24 and 30, so
the encoder's quality holds what the motion uses **(measured)**. Its confidence is an 8-bit gray picture of its own, and the alignment rides in the
depth header.

## The clip camera

An OAK fed a recording is a clip camera, on either backend; the OAK4's is in
[OAK4.md](oak4/OAK4.md#fed-a-recording), and the rest of this section is the OAK-D's.

`oakd.Camera` given the player as its `clips` sends recorded clips through the OAK-D's own pipeline, so the device's
detector and tracker run on them as on the rig. Its `ClipInput` takes the open device's clip queue in place of the
IMU and the sensor controls, as the IMU would report the camera on its bench and there is no sensor; the camera registers its one clip callback and its info callback with the player at its
start, and hands each of its own video frames to the open clip input, none while the device is closed. The player
hands each camera's first `Capture` to its info callback, before it goes out: from its headers, whether the recording
was straightened by its camera, its frames' size and lens, and whether they are still to be mirrored, and its first
tilt and roll. The camera's first open waits for it, as the warp a raw clip needs is built from it. The callback makes the device's
message (planar BGR, or gray) and sends it into the non-blocking queue: that send is the hand-over, as a thread of its
own would add a hop and a copy to every frame. A fed frame is stamped with its recorded capture (`Capture.timestamp`,
on the play's clock), so the device's tracklets come back stamped with it through `capture_time` **(deduction: the
tracker keeps its input frame's stamp, and depthai 2's clock reads the same counter as `perf_counter`)**; a frame
without one is stamped at its send. Each fed frame is numbered from 0 at each open; a gap in the numbers of the video
frames that come back is a clip frame the full host queue (`CLIP_QUEUE_SIZE`) let go, a drop of the camera's clips.
A straight clip keeps the device's number: every OAK-D's first frame back is number 0 (white_space -sim,
2026-11-24); for a raw clip a Warp sits between, which may renumber **(not checked)**. Only video frames are fed; depth would be another input beside it. A raw clip feeds the warp's
input and must be the sensor's size; a straight one passes through and must be the delivered size, its derived height
included. A clip of another size still runs (the XLinkIn's size is a ceiling, the frame carries its own size, the
detector resizes what comes), but every frame-relative setting is off by the ratio: the tracker's vfov and height
gates, the pose distance thresholds. The fix is in the settings file, `camera.resolution` set to the clip's label; the
clip input warns at each change to a wrong size.

## Vimba

The Vimba backend runs one Allied Vision Mako G-125C over GigE through the VimbaPython binding, vendored in
`vendor/vimbapython/` at the repository root, which needs the Vimba 6 SDK (`VIMBA_HOME`, VimbaC). Its thread keeps the camera: `start()`
makes the first try, the thread searches again every `RETRY_INTERVAL` while there is none, and opens it again (user
set, packet size, the panel's values) when no complete frame came for `FRAME_TIMEOUT`; `connected` follows it. The
frames come on Vimba's own thread, which copies them, gives them their rotation as their reprojection and the
settings' mirror, stamps them with their arrival and hands them over; the camera's thread sends the panel's values to the camera and watches that frames arrive.
Without the SDK the binding cannot load: `start()` logs an error and the camera stays unconnected, so an app with
another image source still runs.

The panel is the source of truth: every feature is sent once after the camera opens, over what its user set
loaded. The rate and the mirror are live: the camera takes a new frame rate at any time (`AcquisitionFrameRateAbs`)
and the mirror is a flag on the frame, applied where it is shown. A feature the camera model does not have is a warning, once; a write the
camera refuses (a value it does not take, a control channel that timed out) or a failed read is a warning once per
reason, and is tried again, not switched off. Exposure, gain and the two balance ratios are each the user's
setting, sent while its auto is off, and a `_used` field beside it of what the camera uses now, read back, as on the
OAKs (`exposure_used`, `iso_used`, `balance_used`); turning auto off takes the values in use over as the settings, so
the picture holds; exposure and gain each have a limit for auto, and both autos aim for `target_brightness`,
exposure first and gain after it. `measure_balance` lets the camera measure its white balance once and takes the ratios into the
panel.

## The cameras' health

Health is judged at each level, each part by its own writer, on the app's tick (the camera's `update`), and each
verdict is the `health` at the top of its part's group (`Verdict`: gray, green, amber, red):

| Part    | Amber                                                                             | Gray                          |
|---------|-----------------------------------------------------------------------------------|-------------------------------|
| stream  | its rate more than `FPS_TOLERANCE` (5 %) off `requested_fps` (`StreamMeter`)      | no requested rate (webcam)    |
| IMU     | a tilt or roll deviation past `TILT_STEP` (0.25°) (`ImuReadout.check`)            |                               |

The camera's verdict (`CameraParts`) is red when it does not run, else the worst of its parts', gray counted as green;
its reason is the parts' reasons. The OAK4's device is one of its parts (`Oak4DeviceReadout`): green on the link the user
asked for, amber on the other (`link_used` against `link`), gray while closed.
`CameraSource.status()` hands it as a `CameraStatus`: its `health`, each part's by name, the reason, the video's rate,
the IMU's deviation and the camera's name (`camera 0`, by its `cam_id`). `CameraHealth` asks each camera's status on
the render tick and pins one light on the panel, `health`, the worst camera's, because the groups themselves sit deep
in the panel, where a readout goes to be ignored. Its logic is a `HealthLight` over the statuses
([UTILS.md](../utils/UTILS.md#health-light)): gray until 10 s after its first update; as a camera turns worse one line
in the log names it and why.
Every light, a part's, a camera's and the rig's, writes beside it a hidden `reason` with the text it logs, '' while
green or gray, which the light shows as its hover ([PANEL.md](../panel/PANEL.md)); the rig's names each camera that is
off, with its reason.
Which camera and value is off is drawn on that camera's own view too (`CameraReadingsDraw`, from its status).

- Both OAKs always build their IMU part (`ImuReadout`): on a board without an IMU it stays green with no values, which
  is the board, nothing to fix on site; its view says `no IMU`.
- The deviation is the live reading less the one the straight image is corrected for, the roll past the rotation, so a
  camera off it is straightened by the wrong amount. Each camera checks it against its own correction: the OAK4's
  color and a replay's `TiltCorrection`, the OAK-D's `mount_config`. A camera that follows its IMU
  stays within the step; a device warp, fixed at open, turns amber when its tripod moved, and Straighten fixes it
  ([The OAK-D](#the-oak-d)). A camera without a correction is judged against none (`uncorrected`).
- The streams judged are those the camera has: its video, and the OAK4's and the replay's depth where it is shown.
  The tracker's and the poses' rates are the perception's, not the camera's.
- A replay camera's parts judge as a live camera's: the IMU readout is green without a reading, as a camera without
  an IMU is, and the video and depth meters judge their rates. A recording that gives a replay nothing is in the
  player's light ([Playback](../recording/RECORDING.md#playback)).
- A camera keeps whether it runs itself and writes it into its group (`running`), set where it opens and closes: the
  OAK4 and the OAK-D at an open that fails, a close, and when depthai reports the device lost, which closes it and
  opens it again by the camera's own open path (the link, the lens, the IMU and the clock offset read anew): the OAK4
  on any state of `Pipeline.setDeviceStateCallback` but `RUNNING`, with depthai's own reconnect off
  (`setMaxReconnectionAttempts(0)`, as it stays on the link it had and holds the queues and controls over it); the
  OAK-D, whose depthai 2 reports no state, when `Device.isClosed()` turns true, looked at every `DEVICE_CHECK`
  (0.5 s). USB sees a lost device at once when the watchdog's write fails and within about 3 to 4.5 s when it does
  not, Ethernet within 8 to 12 s **(deduction, from depthai's watchdog)**. A device that stays connected but whose
  frames stop is not opened again; its video rate falls to 0 and turns amber. The Vimba camera runs while it streams;
  a replay from its start to its stop.
- A stream that stopped falls to 0 at the next update.
- An OAK counts its drops itself, where they happen, as the stage `Camera <id>` (`utils.DropWarning`): the OAK4 its
  tracklets, crops, poses, depth and clips, the OAK-D its clips. They are warned of as a stage's are.

## The OAKs' sensor controls

A camera's sensor group, `sensor`, is its OAK's own, a stream (`StreamSettings`) with the sensor mode and two groups,
each with its control: `exposure`, each OAK's own (auto exposure, exposure, ISO, the exposure lock and compensation,
anti-banding, the exposure region, each `_used` value beside its own, in the order they are sent), and `color`, the
same on both (`ColorSettings`, `ColorControl` in `oak_device`: white balance and its lock, brightness, contrast,
saturation, luma and chroma denoise, sharpness). The backend makes the exposure's control, then the color's, on one
control queue. On the OAK4 `Oak4SensorSettings` holds `resolution`, `ethernet_resolution`, `exposure`
(`Oak4ExposureSettings`, `Oak4ExposureControl`) and `color`; on the OAK-D `OakSensorSettings` (mono, white_space) holds
`resolution` and `exposure` (`OakExposureSettings`, `OakExposureControl`), `OakColorSensorSettings` (hd_trio) those and
`color`. Each exposure class gives exposure and ISO its sensor's ranges. The OAK-D's sensor class says which sensor
gives the video: the color one for `OakColorSensorSettings`, else its left mono one; the OAK4 delivers color only.
Each OAK's `Camera` takes the group as its `sensor` argument; an app's camera class declares it, its resolution default
in the group's `defaults`. `ir_lights` (`IrLightSettings`,
`IrLightControl`) holds the device's IR lights, turned off at the close. An app's camera class takes the groups its
cameras use, so the panel shows only those: each declares `sensor`; the OAK-D apps declare `ir_lights`, and an
OAK4 app with depth adds `depth` (`DepthSettings`, its filters) and
`ir_lights`, which light what the mono cameras see for depth (deep_flow), beside the Neural Depth stage of its camera
pipeline.
The camera gets an added group in its constructor, None where the app has none, and builds its stage only when
given it. The OAK4's exposure adds the highest ISO auto
exposure may use (`auto_iso_limit`), which depthai 2 has no call for, and its IMX586's exposure and ISO ranges. Its
stereo pair keeps its own auto exposure **(deduction)**.

`exposure_region` is in fractions of the frame as the camera delivers it; the control sends the box round its corners
on the sensor (`sensor_region`). The OAK4 maps it through the first frame's transformation, the OAK-D through its
warp's reprojection and mirror (`oakd/warp_mesh.py`, `frame_to_sensor`), in the sensor mode's pixels **(deduction:
depthai 2's docs do not say which pixels the region is in)**.

`exposure_compensation` goes to `setAutoExposureCompensation` as its whole number, the same control for every value.
On the OAK4 any value other than 0 makes the image darker than 0; among them + is brighter than − (an upstream
report, depthai 3.12.2). Measured with `scripts/oak4_probe.py --compensation`, live, a dim static scene, 3.5 s per
step, the exposure at its 1/60 s limit so auto exposure works through ISO:

| Compensation | Brightness (luma) | Exposure (µs) | ISO  |
|--------------|-------------------|---------------|------|
| 0            | 115.2             | 16277         | 2661 |
| −3           | 56.6              | 16277         | 458  |
| −2           | 60.4              | 16277         | 522  |
| −1           | 64.1              | 16277         | 598  |
| +1           | 78.1              | 16277         | 946  |
| +2           | 82.0              | 16277         | 1065 |
| +3           | 92.9              | 16277         | 1474 |

A camera builds a group's stage also only where its device has it: a device without IR lights (`has_ir_lights`, `getIrDrivers` empty) no IR control, a camera on clips no sensor control. The
group's values then do nothing; a value off its default is no sign a person set it, so nothing is refused for it.

## The OAK-D

**The IMU's turn.** The OAK-D's IMU sits a quarter turn about the optical axis, which
`getImuToCameraExtrinsics` does not encode (`oakd.imu.IMU_BOARD_ROLL`, -90). It is measured: on the rig all four
cameras read a roll of -90° with a correct tilt, and only a turn about the optical axis does that, since it leaves
`gz` and `hypot(gx, gy)` alone, so the tilt survives and the roll moves by a constant. It is a property of the board,
so a constant and not a setting: four tripods set apart cannot agree on a quarter turn by chance. It claims the
quarter turn and nothing more: a spirit level left a residual of about -0.85° on three of four units, which is not
folded in, because -90 is the board's layout and -0.85 the mean of three samples. Below a degree is per unit and
belongs in the IMU's zero offset; the fourth unit needs -2.25 sitting level, a sensor fault, probably from a fall, which no
shared constant could absorb.

**The factory calibration.** Its model is a pinhole with a rational distortion polynomial (`Perspective`, 14
coefficients); its `fx` is the scale at the optical axis, and on these lenses the distortion keeps radius linear in
angle to 0.5 % out to 75°, so `fx` is the equidistant focal and `(cx, cy)` the optical center. `getCameraIntrinsics`
at the mode's size accounts for the 720-row center crop (it moves `cy` by 40). `lens_field` of `fx` tells the two
sensor variants apart (129° against about 97°).

**The IMU.** Both OAKs' pipelines read `ACCELEROMETER_RAW` and not `GRAVITY`: gravity is a fused output that needs the
IMU's own DSP, which the BNO086 boards have and the BMI270 ones do not; a camera on a tripod is still, so the
averaged raw accelerometer is the gravity vector, on every board. A few hertz is enough for a tripod. The node is
created on the sensor's frames, not with clips; a board without an IMU never sends. The OAK-D subscribes only when
`getConnectedIMU` names a sensor, the OAK4 always.

**Straighten.** A device warp's mesh is fixed per open in both depthai versions **(seen in Luxonis's docs)**, and a
tilt change on a cylinder is no homography, so ImageManip's live homography cannot follow it **(deduction)**. So the
warp is calibrated explicitly, in the warp's own group (`WarpSettings`, `warp`), which an app's OAK-D camera class
adds (white_space's and hd_trio's, at either placement) and passes to the camera: `straighten`, a button per camera, writes the IMU's raw reading, before its zero offset and holding the
rotation, into `tilt_calibrated` and `roll_calibrated`, and reopens that camera only, the others running on; the
settings file keeps them when saved. Every open builds its mesh from them, the zero offset and the rotation applied
(`calibrated_orientation`). A camera never straightened, or without the
group, opens at 0 and 0. The callback only sets an event; the camera's thread writes the fields, closes and opens
(about 8 s on the OAK-D). With no IMU reading, with clips, at `PC` or with `tilt_correction` off it logs and does
nothing. The OAK4's color, whose frame follows the IMU, has no warp group and no button. Each
camera's button is its own, as a shared one
fires every camera (`Field.fire`); white_space's and hd_trio's camera group has one that presses each camera's in
turn. The IMU keeps being read while running, and the IMU's `health` turns amber when the tripod moved since the
calibration.

**Raw clips.** A clip comes off the video output, after the warp, so it carries the rotation, the mirror and the
square crop it was shot with. A chunk says whether its frames are straight (`ChunkInfo.straightened`); at `CAMERA` the
OAK-D warps one whose `straightened` is False and logs it, and takes None as straight, as it always straightened on the
device. A raw clip (equidistant, before the warp reprojected) is the sensor through the rotation and the mirror it was
shot with, so its mesh is the live one read through those
(`clip_warp_mesh`): one rule for the live and the clip warp. It is warped at the tilt and roll its first frame
recorded (the first capture's `camera` row, the roll less the rotation), and at `view_tilt` and roll 0 where none was recorded. A raw clip at a quarter turn is not built, as the
clip has the sensor's size. The geometry a clip was shot with is not stored with it.

**The lens's reach.** `fov` is a cylindrical frame's span, and the lens must reach half of it on each side of its own center,
which is not the frame's; where it falls short, the edge columns near the horizon read past the sensor and go black.
A pixel or two is logged as information; more is a settings file to fix (a smaller `fov`), and
warns.

**Where it straightens.** `reprojection_placement` (`ReprojectionPlacement`, `oakd/settings.py`) places the
OAK-D's reprojection: `CAMERA`, its warp's mesh on the device, or `PC`, the uploader's GPU grid. white_space places
it on the device, as its detector runs on the OAK-D, and hd_trio, as its recordings come from the warp.

**At `PC`.** The pipeline has no warp: the sensor's frame goes to the video output and the detector as it comes,
and carries the warp's reprojection (`warp_reprojection_of`) and the mirror, for the uploader to straighten. It looks
at `view_tilt`, roll 0, until the IMU reads, and is made anew when the IMU's tilt or roll moves `TILT_STEP`, as the
OAK4's color frame; it has no Straighten. The exposure region is in the sensor's own frame.

**The detector.** The OAK-D runs the model pipeline its app passes to the constructor, its `ModelPipeline`: `OFF` or
`PERSONS`, its YOLOv8n and the device's tracker, `square`, the frame shape its app hands the constructor (hd_trio's
`SQUARE`), picking the blob. The OAK4 runs the camera pipeline its app
writes out from the module's stages (`CameraPipeline`, [OAK4.md](oak4/OAK4.md#the-backend)). The detector takes its confidence and its
overlap (IoU) from the camera's person detector settings (`CameraPersonDetectorSettings`): the OAK-D at each open,
as depthai 2 fixes them in the pipeline, the OAK4 live. The wide blobs are built on tools.luxonis.com from the stock ultralytics yolov8n weights,
OpenVINO 2022.1, at 512 x 448 for the tall cylindrical frame (1280 x 1152 at P800 is 1.111; 512 x 448 is 1.143; the
P720 frame of 1280 x 960 is 1.333, a 17 % mismatch a 512 x 384 blob would close). They have the pixel count of the
640 x 352 they replaced (229 k against 225 k), so the same inference cost, confirmed on the rig with the tracker's rate at
the input rate on all four cameras. The 640 x 352 files and the 5-shave builds stay in `data/models` for reference;
nothing selects them. The clip camera's blob has one shave more (7 against 6): with no sensor on the device, the
ISP's share of the SHAVEs is free for the network. The frame is stretched into the blob (`setKeepAspectRatio(False)`), never cropped or
letterboxed: nothing at the frame's edges goes undetected, and the detections' normalized coordinates map 1:1 onto
the full frame, so an aspect mismatch costs detection quality, never geometry, and the tracker's azimuths are right
whatever blob is in use. The input size is read off the blob, so a file name and a size cannot disagree.

**Capture time.** The OAK-D stamps through the same `capture_time` as the OAK4, on depthai 2's clock mapping, and
gave no capture time after now where the OAK4 does ([Capture time](oak4/OAK4.md#capture-time)). Seven opens, each its
own process, five straight after the previous one closed the camera and two after a 10 s pause; one OAK-D in
white_space's setup (mono, wide, P800, the detector), 20 s from each open's first message, 2026-11-24:

| Measure                                  | 23 fps (`input_fps`)  | 30 fps                    |
|------------------------------------------|-----------------------|---------------------------|
| Opens with a capture time after now      | 0 of 7                | 0 of 7                    |
| Frames delivered                         | 23 fps                | 23 fps                    |
| Frames, capture to arrival, median       | 19.3 to 19.8 ms       | 193 to 197 ms             |
| Tracklets, capture to arrival, median    | 111 to 118 ms         | 527 to 533 ms             |

Above 23 fps the detector cannot keep up **(site fact)**. Asked for more, the device still delivers 23 fps and its
frames queue on it, so the latency grows over the first seconds to the queues' depth **(deduction)**.

A frame and its tracklets carry one device stamp, so through the device's one offset they get one capture time. One
OAK-D in white_space's setup, opened first and its pipeline started on it, 30 s, depthai 2.30, 2026-11-27:

| Measure                                  | Result                                      |
|------------------------------------------|---------------------------------------------|
| Tracklets against their video frame      | same stamp and sequence number, 686 of 686  |
| `perf_counter` minus `dai.Clock`         | −8.3 µs first, −3.7 µs last, −53 to −0.9 µs |

## The camera beside perception

A device owns what runs on it: the camera owns its compiled models and its stage lists (the model chain, the depth),
as perception owns the PC's models, and neither defines the other's. The camera's pipeline has its settings classes in
this package, one per component it runs, and takes no settings object of the PC's pipeline. The backends (`oak4`,
`oakd`) import neither perception, the tracker nor `modules/pose`; perception and the tracker import the camera
contract. Where the camera's pipeline and the PC's run the same rule, each holds its own copy, and the parity guards
keep them equal ([PERCEPTION.md](../perception/PERCEPTION.md#its-models-and-settings)).

## The package's parts

| Part                 | Holds                                                                                               |
|----------------------|-----------------------------------------------------------------------------------------------------|
| `source.py`          | `CameraSource`, `ClipSource` and their callbacks                                                    |
| `frame.py`           | `CameraFrame`, `FrameType`, `ImuReading`, `SensorReading`, `DepthAlignment`,                        |
|                      | `straight_image`, `straight_corners`, `bgr_frame`                                                   |
| `tracklet.py`        | `CameraTracklet`, `CameraTracklets`, `TrackingStatus`, `Tracklet` (a player as a tracker hands it   |
|                      | on)                                                                                                 |
| `pose.py`            | `CameraCrop`, `CameraPose`, `CameraPoses`                                                           |
| `masks.py`           | `CameraMasks`, `NO_SLOT`                                                                            |
| `camera_players.py`  | `CameraPlayers`: the players a camera that picks its players holds, of its crop lists, and          |
|                      | `named_tracklets`, the tracklets named by their crop list's slots                                   |
| `track_codec.py`     | `CameraTrackCodec`, `TrackletTrackCodec`, `MasksTrackCodec`, `CameraTrackInfo`: the camera's        |
|                      | tracks in a recording                                                                               |
| `replay/`            | `Camera`, `ReplayCameraSettings`: the camera of a recording                                         |
| `settings.py`        | `SourceSettings`, `CameraSettings`, `StreamSettings`, `ImuSettings`,                                |
|                      | `ImuReadoutSettings`, `Rotation`, `Projection`                                                      |
| `stream_meter.py`    | `StreamMeter`, `FPS_TOLERANCE`, `update_readout`                                                    |
| `imu_readout.py`     | `ImuReadout`                                                                                        |
| `camera_status.py`   | `CameraStatus`, `CameraParts`, `HasCameraStatus`                                                    |
| `camera_health.py`   | `CameraHealth`, `CameraHealthSettings`                                                              |
| `depthai_backend.py` | `oak_backend`, `require_backend`                                                                    |
| `geometry/`          | `sensor_modes`, `lens`, `frame_window`, `reprojection`, `warp`, `orientation`,                      |
|                      | `tilt_correction`, `flips`, `depth_projection`, `mount` (`MountConfig`, the open log's frame        |
|                      | and lens lines)                                                                                     |
| `oak_device/`        | the code both OAKs share that reads the same on depthai 2 and 3: `capture_clock` (a                 |
|                      | message's capture time), `sensor_reading` (a frame's exposure and ISO), `calibration`               |
|                      | (IMU extrinsics), `sensors`, `tracklets` (`TRACKING_STATUS`, `camera_tracklet`),                    |
|                      | `sequence_gaps` (the numbers a stream skipped), `system_logger` (the device's load),                |
|                      | `accelerometer`, `detector` (its thresholds),                                                       |
|                      | `sensor_settings`, `sensor_control` (the color's and the IR lights' settings and controls, and     |
|                      | what both exposure controls take)                                                                   |
| `oakd/`              | the OAK-D: `camera`, `clip_input`, `exposure_control`, `pipeline`, `warp_mesh`, `settings`,         |
|                      | `sensor`, `device`, `imu`, `models`, `calibration` (its lens), `straighten`,                        |
|                      | `warp_settings` (`WarpSettings`)                                                                    |
| `oak4/`              | the OAK4's parts: `camera`, `clip_input`, `exposure_control`, `pipeline`, `settings`, `sensor`,     |
|                      | `device`, `device_readout`, `imu`, `camera_pipeline` (what an app's pipeline is), `messages`,       |
|                      | `depth_frames` (with `depth_match`), `calibration` (the color frame's lens), `color_warp`; and      |
|                      | `stages/`, the stages                                                                               |
|                      | an app's pipeline is written from, each file its camera half beside its PC half                     |
|                      | ([OAK4.md](oak4/OAK4.md#the-backend))                                                               |
| `vimba/`, `webcam/`  | the Mako over GigE, the PC's own camera                                                             |

The package's `__init__.py` exports what other packages use; a backend takes the geometry from `geometry`'s, and an
OAK backend what both OAKs share from `oak_device`'s, which only the OAK backends import, so the contract never loads
depthai.

`oak_device` holds only code that reads the same on depthai 2 and depthai 3. The OAK-D is white_space's and
hd_trio's camera, on depthai 2; new work is for the OAK4. Code that would read differently on the two stays in its
backend, so shared code never binds the OAK4 to depthai 2.
Recording and playback are `modules/recording`, which the camera uses: its tracks and the replay camera are
here; the cameras'
sync (`CameraSync`) is `modules/perception`'s, beside `PerceptionFrameJoin`.

## What no settings file runs

Kept, and listed so a reader knows what is live:

| Code                            | Runs when                                     | In a settings file |
|---------------------------------|-----------------------------------------------|--------------------|
| `SlotJoin`, the pose stages     | deep_flow; low_flow's `device` `CAMERA`       | both               |
| `TrackerReceiver`               | the probe's `PERSONS`; no app                 | none               |
| `vimba`, `webcam`               | smile's image source                          | smile              |
| `oakd.Camera` with `clips`      | hd_trio and white_space in -sim, `replay` off | both               |
| `oak4.Camera` with `clips`      | low_flow and deep_flow in -sim, `replay` off  | none               |

