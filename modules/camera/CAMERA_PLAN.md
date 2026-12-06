# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. The camera's settings are its parts

Each part of a camera has its own settings class, so its own group, and the camera is handed each part's group by
name. The app owns which parts it uses and their order: it writes its camera class whole, a plain `BaseSettings`
subclass of `CameraSettings` that lists the parts as groups, top to bottom in panel order, each a ready-made part
class from `modules/camera`. Today cam_0's settings are a chain of six classes (`SourceSettings` > `CameraSettings` >
`RigCameraSettings` > `OakDeviceSettings` > `Oak4CameraSettings` > the app's), each adding loose root fields, 18 on the
OAK4, all `Field.INIT` or `Field.DISPLAY`, and the order of its groups is set by inheritance and the `imu` group's
`last=True`; the sensor is `SensorSettings` > `ColorSensorSettings` > `Oak4SensorSettings`, so `auto_iso_limit` lands
last, among the color values **(seen)**.

A part stays shared where every camera that has it takes it unchanged, with no switch, override or dummy value:
`StreamSettings` with `StreamMeter`, the imu classes with `ImuReadout`, `ColorSettings` with `ColorControl` and
`IrLightSettings` with `IrLightControl` (one code serves depthai 2 and 3 today **(seen)**), and `TiltCorrection`,
which takes plain values. Where a camera's part differs, the camera owns it whole: its settings class, in the order
the code uses its fields, with no base class, and the code that fills or sends it, typed on that class. Each OAK
owns its exposure, its device and its reprojection this way.

The camera when topic A is built. A group comes after what it depends on: the device opens first; the IMU, how the
camera hangs, depends only on the device; the sensor makes the video; the IR lights light the mono images the depth
is made from; the depth; the reprojection works on the finished image and depth; the device warp's calibration last.
Health is first in a group that has one. The order is the order the app's class lists its groups.

| Camera             | Root                                                                           | Groups                                                     |
|--------------------|--------------------------------------------------------------------------------|------------------------------------------------------------|
| OAK4, deep_flow    | `health`, `running`, `requested_fps`                                           | device, imu, sensor, ir_lights, depth, reprojection        |
| OAK4, low_flow     | the same                                                                       | device, imu, sensor, reprojection                          |
| OAK4, smile        | the same                                                                       | device, imu, sensor, reprojection                          |
| OAK4, the probe    | the same                                                                       | device, imu, sensor, ir_lights, reprojection               |
| OAK-D, hd_trio     | the same                                                                       | device, imu, sensor (color), ir_lights, reprojection, warp |
| OAK-D, white_space | the same                                                                       | device, imu, sensor (mono), ir_lights, reprojection, warp  |
| Vimba              | `health`, `running`, its own `rotation`, `mirror`, `user_set`, `requested_fps` | sensor; smile's own groups after                           |
| webcam             | `health`, `running`, its own `rotation`, `mirror`                              | sensor                                                     |
| replay             | `health`, `running`                                                            | sensor, imu, as now                                        |

The OAK4's sensor holds the groups exposure and color; the OAK-D's color sensor the same, its mono sensor exposure only.

Each step moves the keys it changes in every settings file it touches (`data/settings/...` of deep_flow and low_flow,
smile's `Smile.json`, hd_trio's `studio.json` and `umu.json`, white_space's `public.json` and `studio.json`), in its
own commit, so every app loads after each step. Until A6 an app's class still extends its backend's class and adds
the part groups of A3 to A5; their panel order is right from A6.

1. **`model_path` stops being a setting.** Problem **(seen)**: it holds `"data/models"` in every settings file and
   is read only by deep_flow's and low_flow's `main` to hand to their camera pipeline, by the OAK-D's `Camera`, by
   the probe and by `perception_parity.py`'s `run_camera`: a fixed folder, not the user's. Change: one `MODELS`, the
   repository's `data/models` resolved from the file, beside the archive names in `oak4/stages/models.py`, imported
   by `apps/deep_flow/camera_pipeline.py`, `apps/low_flow/camera_pipeline.py` (whose pipelines drop their `models`
   argument) and the probe; on the OAK-D, in `oakd/pipeline.py`, read by `model_path()` in place of its folder
   argument, and `OakCameraSettings.model_path` goes (no other change to the OAK-D). With it: the field leaves
   `DeepFlowCameraSettings`, `LowFlowCameraSettings`, `ProbeCameraSettings` and `OakCameraSettings`, and hd_trio's
   and white_space's `OakGroup` with its share; the key leaves every settings file of deep_flow, low_flow, hd_trio
   and white_space; `scripts/perception_parity.py`, committed whole, its uncommitted `settings.requested_fps` line
   from another thread included; `LOW_FLOW.md`. Check: the apps' `test_camera_pipeline`, oakd's `test_pipeline`, the
   apps' settings-file tests, pyright.

2. **Projection, strip width and square become fixed structure the app hands its cameras.** Problem **(seen)**:
   `projection`, `fov` and `square` are `Field.INIT` settings, but no user chooses them: the projection follows the
   app's use (white_space's tracker is built on its panorama; every other app's settings files hold `PERSPECTIVE`);
   the OAK-D's `fov` is white_space's root `fov`, which its tracker and light share too, relayed into each camera
   through `OakGroup`; `square` is part of hd_trio's pipeline, and white_space's settings files hold it `false`;
   `projection` is read by no Vimba or webcam code. Change: the OAK-D's `Camera` takes `projection: Projection`, a
   required argument with no default, so white_space cannot forget it, `fov: float | None = None` (the strip a
   `CYLINDRICAL` frame spans) and `square: bool = False`; it builds its `MountConfig` with them where it reads
   `settings.projection` and `settings.fov` now, refuses a `CYLINDRICAL` projection without `fov` at construction
   with a `ValueError` naming the missing strip width, and a perspective camera ignores `fov`; `self.square` goes on
   as today to `frame_size` (`out_size`) and `build_pipeline` (the blob by `model_path()`, `setKeepAspectRatio`). The
   OAK4's `Camera` takes `projection: Projection = Projection.PERSPECTIVE`, for `check_projection` and its
   `TiltCorrection`, which work as now, so it can still draw the cylinder for an app without a pipeline. white_space's
   `main` holds `PROJECTION = Projection.CYLINDRICAL` beside `DATA_PATH` and passes it with `settings.setup.fov`
   (`Field.INIT`, read after `initialize()`, before the cameras are built) to its OAK-D `Camera`s, live and in -sim;
   hd_trio's `main` holds `PROJECTION = Projection.PERSPECTIVE` and `SQUARE = True` beside `DATA_PATH` and passes
   both to its three OAK-D `Camera`s and `SQUARE` to its `frame_size`; the OAK4 apps pass nothing. `projection`
   leaves `CameraSettings` and `OakCameraSettings`, `fov` leaves `RigCameraSettings`, `square` leaves
   `OakCameraSettings`. With it: `oak4/camera.py`, `oakd/camera.py`, `oakd/settings.py`; deep_flow's and low_flow's
   `main` (the replay's `TiltCorrection` on its default `PERSPECTIVE`, without a projection argument); the probe (its
   `TiltCorrection` on the default `PERSPECTIVE`, its `Camera` handed no projection); `scripts/convert_recording.py`
   (`tilt_correction` builds on the default `PERSPECTIVE` and reads no `projection` key) and
   `modules/recording/tests/test_convert_recording.py` (`FLOW` and `SMILE` lose `projection`); white_space's
   `OakGroup` loses `fov` with its share to `cam_N`, and the root's share of `fov` to `camera` goes (the tracker's
   and the light's stay); hd_trio's and white_space's `OakGroup` lose `square` with its share; `projection` leaves
   every settings file (deep_flow, low_flow, smile's `oak4`, `camera` and `webcam`, hd_trio's and white_space's
   cameras), `fov` leaves deep_flow's, low_flow's and smile's `oak4` (white_space keeps its root `fov`), `square`
   leaves hd_trio's and white_space's; oakd's `test_camera_pipeline` (its `square=False`, its cameras built with
   `projection=Projection.CYLINDRICAL, fov=127.0`, the panorama its warp and PC tests are written on, and one case for
   the refusal of a `CYLINDRICAL` camera without `fov`) and every other oakd test that builds a `Camera` (a
   `projection`); oak4's `test_frame_flags` (the projection handed to the `Camera`, not set in its settings);
   `CAMERA.md` (the contract: the flat `cam_0.fov` keys and the `projection` bullet, now the app's to hand; `fov` as
   the strip the app hands; the detector's `square`), `OAK4.md`, white_space's `CALIBRATION.md` (`projection`
   `CYLINDRICAL` on every camera as its `main` hands it). Check: the camera, oak4, oakd, oak_device and replay tests,
   the apps' settings-file tests, the guard tests, pyright.

3. **The reprojection group, each OAK's own.** Problem **(seen)**: `rotation`, `mirror`, `view_tilt`,
   `tilt_correction`, `frame_height` and the OAK-D's `reprojection_placement` are loose at the root; `frame_height`
   is read only by the OAK-D, and the Vimba's `mirror` is live where the others' is `Field.INIT`. Change: each OAK
   writes its own class, in the order the frame takes them (turned, aimed, corrected by the IMU, the straight image
   mirrored): `Oak4ReprojectionSettings` (`rotation`, `view_tilt`, `tilt_correction`, `mirror`) and
   `OakReprojectionSettings` (the same four, then `frame_height`, `reprojection_placement`). Each OAK's `Camera` takes
   it as its `reprojection` argument and reads it where it reads the root now; each app's camera class declares it
   as `reprojection` (deep_flow, low_flow, smile's `_Oak4Settings`, `ProbeCameraSettings`, hd_trio, white_space). The
   Vimba and the webcam get no reprojection group: `rotation` and `mirror` stay plain fields of
   `VimbaCameraSettings` (`rotation` `Field.INIT`, `mirror` live, as now) and `WebcamCameraSettings` (both
   `Field.INIT`), and their keys stay where they are. `Rotation` and `Projection` stay in `modules/camera/settings.py`;
   `TiltCorrection` takes the values as now, and `device_warp_orientation` takes `tilt_correction: bool` in place of
   `RigCameraSettings`. The fields leave `CameraSettings`, `RigCameraSettings` and `OakCameraSettings`;
   `requested_fps` moves from `RigCameraSettings` to `CameraSettings`, which then holds `health`, `running` and
   `requested_fps` (A6); `VimbaCameraSettings` and `WebcamCameraSettings` extend `SourceSettings`, as the Vimba's
   live `requested_fps` up to 30 is its own and the webcam has none. Written more than once: `view_tilt`,
   `tilt_correction` twice (OAK4, OAK-D), `rotation` four times, `mirror` three times as `Field.INIT`. With it:
   `oak4/camera.py`, `oakd/camera.py`, `oakd/settings.py`, `oak_device/straighten.py`, `vimba/settings.py`,
   `webcam/settings.py`; deep_flow's and low_flow's `main` (the replay's `TiltCorrection` from `cam.reprojection`,
   the `Camera` handed it); the `int(cam.rotation)` they hand `replay.Camera` as `rotation` goes, as the replay reads
   it only without a `tilt_correction` and they always hand one **(seen)** (smile's, handed no correction, stays);
   hd_trio's `main` (`frame_size` on `reprojection.frame_height`, the `Camera`s handed it), white_space's `main`
   (the same) and its `OakGroup`'s shares of `view_tilt` and `frame_height`, now to `reprojection.*`; smile's
   `main` (its OAK4 handed its group); the probe (its `TiltCorrection`, and the `mirror`, `rotation`,
   `tilt_correction` and `view_tilt` it sets);
   `scripts/convert_recording.py` (`rotation`, `view_tilt` and `tilt_correction` read from the camera's
   `reprojection` where it has one, else from the camera's root, smile's Vimba) and `test_convert_recording`'s `FLOW`
   (its values under `reprojection`; `SMILE` unchanged); the keys move in the OAK cameras of every settings file;
   oak4's `test_frame_flags`, oakd's `test_camera_pipeline` and `test_straight_marks`, the vimba and webcam tests
   (their classes on `SourceSettings`); `CAMERA.md` (the `CameraSettings` bullet on rotation and mirror, the tilt
   correction), `OAK4.md`, white_space's `CALIBRATION.md` (mirror). Check: the camera, oak4, oakd, oak_device,
   vimba, webcam and replay tests, the recording tests, the apps' settings-file tests, the guard tests, pyright.

4. **The device group, each OAK's own.** Problem **(seen)**: `device_id`, `link`, `link_used`, `cpu`, `memory` and
   `temperature` are loose at the root; each backend writes them itself (`cpu` in its `_system_callback`, `memory`
   and `temperature` in the shared `system_readings`, `link_used` at open and close), and the link verdict is a
   string the OAK4 hands to `CameraParts.update`. Change: each OAK owns its device group and the code that fills it.
   The OAK4: `Oak4DeviceSettings` (`health`, `device_id`, `link`, `link_used`, `cpu`, `memory`, `temperature`) and
   its writer `Oak4DeviceReadout` in `oak4/device_readout.py`, a part of the camera beside `StreamMeter` and
   `ImuReadout`: the camera tells it the link it opened on, the system message and its close; on the tick it judges
   green on the link asked for, amber on the other (its reason the log's "on X, not Y"), gray while closed. The
   OAK-D: `OakDeviceSettings` in `oakd/settings.py`, the same without `health` and `link`, as it has no link to
   choose; `oakd/camera.py` fills it where it fills the root now, and it is no part. Each OAK's `Camera` takes it as
   its `device` argument; each app's camera class declares it as `device`. `CameraParts` takes the device as one
   more part, its parts typed by a `CameraPart` protocol (name, health, reason) that the three writers meet, and
   `update` loses its link argument; the root's `health` description loses "amber on another link". Shared, as both
   OAKs use them unchanged: `add_system_logger`, and `system_readings`, which reads the memory and temperature both
   messages carry alike and now returns them, as the class it wrote goes. The chain's `OakDeviceSettings` in
   `oak_device` goes, `Oak4CameraSettings` and `OakCameraSettings` extending `RigCameraSettings`, and `WarpSettings`,
   then alone in `oak_device/device_settings.py`, moves to `oak_device/warp_settings.py`. Written twice (OAK4,
   OAK-D): the fields `device_id`, `link_used`, `cpu`, `memory`, `temperature`, and the writing of the readings and
   their clearing at close. With it: `oak4/camera.py`, `oakd/camera.py`, `camera_status.py`, the OAK4's
   `CameraParts.update` call; the apps' `main` (each OAK `Camera` handed its group); the probe (`device.device_id`,
   and its reads of `cpu`, `memory`, `temperature`, `link_used` and `link`) and `perception_parity.py`
   (`device.device_id`); the keys move in deep_flow's, low_flow's, hd_trio's, white_space's and smile's settings
   files; `CAMERA.md`, `OAK4.md` (camera load). Check: the camera, oak4, oakd and replay tests (`test_camera_status`,
   both `test_system_readings`, oak4's `test_imu`), the settings-file tests, pyright.

5. **The sensor group, each OAK's exposure its own.** Problem **(seen)**: exposure and color are one flat group by
   inheritance (`ColorSensorSettings` extends `SensorSettings`, `ColorSensorControl` extends `SensorControl`, which
   the OAK4's `Oak4SensorControl` extends again), and `resolution` and `ethernet_resolution`, read only by the
   backend that opens the sensor, sit at the root. Change: each OAK owns its exposure settings and its exposure
   control, whole, typed on its own class: `Oak4ExposureSettings` with its IMX586 ranges (`auto_iso_limit`,
   `anti_banding`, `exposure_compensation`, `auto_exposure`, `auto_exposure_lock`, `exposure`, `exposure_used`,
   `iso`, `iso_used`, `exposure_region`, in the order they are sent, each `_used` beside its value) and
   `Oak4ExposureControl` in `oak4/exposure_control.py`, the region placed by the first frame's transformation, with
   `frame_to_sensor`, which moves there from `oak4/control.py`; the OAK-D's `OakExposureSettings`, the same without
   `auto_iso_limit`, with its ranges, and `OakExposureControl` in `oakd/exposure_control.py`, the region placed at
   the open. Shared in `oak_device`: `ColorSettings` (`auto_balance`, `auto_balance_lock`, `balance`, `balance_used`,
   `brightness`, `contrast`, `saturation`, `luma_denoise`, `chroma_denoise`, `sharpness`) with `ColorControl`, the
   same on both OAKs; the backend makes the exposure's control, then the color's, so the values go out in today's
   order. Shared too, as both exposure controls use them unchanged: `AntiBanding` with its depthai map,
   `COMPENSATION_RANGE`, which stays in `oak_device/sensor_settings.py` beside `AntiBanding` and the color ranges,
   `sensor_region`, `ToSensor`, `ControlQueue`, `frame_readings`. `Oak4SensorSettings` extends `StreamSettings` (its
   health first) with `resolution`, `ethernet_resolution` and the groups `exposure` and `color`; the OAK-D's
   `OakSensorSettings` (`resolution`, `exposure`) and `OakColorSensorSettings` (`resolution`, `exposure`, `color`),
   each extending `StreamSettings`, neither the other. Each OAK's `Camera` takes it as its `sensor` argument, the
   OAK-D its color from the argument's class; each app's camera class declares it as `sensor`, its resolution
   default in the group's `defaults`, which reach the child's own fields: deep_flow's and low_flow's `P1080`, which
   leaves their `Oak4Group`'s `cam_0` group, smile's `P2160`, which replaces its `_Oak4Settings.resolution`. The
   OAK4's refusal of a mono sensor goes, as its sensor class always has color. `SensorSettings`,
   `ColorSensorSettings`, `SensorControl`, `ColorSensorControl`, `Oak4SensorControl` and `oak4/control.py` go.
   Written twice (OAK4, OAK-D): the nine exposure fields and the whole exposure control (its bindings, its sends, the
   manual values taken over from the ones in use, the read-back, `_send`, the close); the OAK-D's `resolution` and
   `exposure` lines (mono, color). With it: `oak4/camera.py`, `oakd/camera.py`, white_space's `main` (its color test
   on the `sensor` group's class), low_flow's and hd_trio's `main` (`sensor.resolution`); the probe (which imports
   the control from `oak4`'s `__init__`, and its `resolution`, `ethernet_resolution` and `sensor.*` exposure reads
   and writes, now `sensor.exposure.*`) and `perception_parity.py` (`sensor.resolution`); white_space's and
   hd_trio's shares to `sensor.resolution` and `sensor.exposure.auto_exposure`; the keys move in every app's settings
   file; `camera/tests/test_settings.py` (its `_SensorCamera` and its sensor tests on an OAK's sensor class);
   `CAMERA.md` (the sensors), `OAK4.md`, white_space's `CALIBRATION.md`. Check: the oak_device, oak4, oakd and camera
   tests (`test_sensor_control`, `test_control` as the OAK4's exposure control test, a new oakd exposure control
   test, `test_sensor_settings`, `test_refusals`, `test_settings`), the settings-file tests, pyright.

6. **Each app writes its camera class whole.** Problem **(seen)**: after 2 to 5 a camera is still handed one object
   for its status and its IMU, the chain `RigCameraSettings` > `Oak4CameraSettings` / `OakCameraSettings`, which the
   apps extend; the OAK-D reads its IR lights off it; and the `imu` group comes last only by `Group(last=True)`, its
   one user in `modules/` and the apps' settings and `main` files. An order mark lets an extended class hide a wrong
   layout of its groups. Change: `CameraSettings` (`health`, `running`, `requested_fps`) is the camera's own status,
   used unchanged by the OAK4 and the OAK-D, and every app's camera class extends it and only it: every such camera
   has exactly these three, the camera writes `health` and `running` into it, and paths such as
   `cam_0.requested_fps` stay, so deep_flow's and low_flow's `input_fps` share and hd_trio's `requested_fps` share are
   unchanged. It extends `SourceSettings` (`health`, `running`), which the replay and the webcam take whole; the
   Vimba takes `SourceSettings` with its own live `requested_fps` (A3). Each OAK's `Camera` takes `settings:
   CameraSettings` and `imu: ImuSettings`, the OAK-D `ir_lights: IrLightSettings | None` as the OAK4 does, besides the
   parts of A3 to A5, and reads no part off an app's class. The app classes list their groups in the table's order:
   `DeepFlowCameraSettings`, `LowFlowCameraSettings`, smile's `_Oak4Settings`, `HdTrioCameraSettings`,
   `WhiteSpaceCameraSettings`, the probe's `ProbeCameraSettings`. `RigCameraSettings`, `Oak4CameraSettings` and
   `OakCameraSettings` go. The `last` option goes from `modules/settings`: the parameter and its docstring in
   `group.py`, the stable sort on it in `BaseSettings.__init__` (`base_settings.py`), `tests/test_group_order.py`,
   and its line in `SETTINGS.md`'s groups section; the panel does not read it. With it: `modules/camera/settings.py`,
   `modules/camera/__init__.py`, `oak4/__init__.py`, `oakd/__init__.py`, `oak4/camera.py`, `oakd/camera.py`; the
   apps' `settings.py` and `main` (deep_flow, low_flow, hd_trio, white_space, smile); the probe and
   `perception_parity.py` (their `Camera` handed each group); the tests that build the chain classes: oak4's
   `test_clip_input`, `test_control` (its `DepthCameraSettings` and the check that the camera has no `depth`),
   `test_drop_readings`, `test_frame_flags`, `test_imu`, `test_refusals`, `test_retry`, `test_system_readings`;
   oakd's `test_camera_pipeline`, `test_clip_input`, `test_frame_readings`, `test_frame_stop`, `test_retry`,
   `test_sensor_settings`, `test_straight_marks`, `test_system_readings`; `camera/tests/test_settings.py` (the root
   is `health`, `running`, `requested_fps`; the imu-last test goes); the settings files rewritten in the classes'
   group order, no key moving; `CAMERA.md` (the backend settings bullets, the readings bullet, the file table and the
   contract's list of classes), `OAK4.md`. Check: the settings, camera, oak4, oakd and replay tests, the apps'
   settings-file tests, the guard tests, pyright.

Venvs: `.venv-oakd` for the oakd tests, white_space's and hd_trio's settings-file tests and `pyright.oakd.json`;
`.venv` for the rest.

## Open

- smile's `CameraSettings` extends `VimbaCameraSettings` to add its sources and groups, the one app class left that
  extends a camera's class after A6 **(seen)**. Does the Vimba become a group of smile's camera class (its keys then
  under `camera.vimba`, `vimba.Camera` handed the group), and in A6 or when the Vimba is reworked?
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
  settings side it is a sensor group with the exposure group and no color group, as the OAK-D's mono sensor in topic A;
  the refusal A5 removes comes back as that choice then. Not built until an app needs it.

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
