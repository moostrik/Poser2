# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. A light says why

Who owns it: whoever sets a light knows why it is amber or red, and already says so in the log; the panel's light
shows what it is given. Today the reason is only in the log, and the hover of a light shows its fixed description
**(seen, `panel/controls.py` `Status`)**. Only the player also writes its reason to a field, shown as a box of its own.

- **A1. A light's hover shows its reason.** Problem: a light turns amber and the panel does not say why; the user has to
  open the log and find the line. To do: `Field` gets a hint `reason`, the `Field[str]` that holds the light's reason,
  beside `options`, which names its value. `Status` watches it and shows it as the hover of the whole light, word
  and lamp: the reason while it is not empty, else the description. A reason field is `Field.DISPLAY` and
  `visible=False`: no box, the panel looks as now. The player's `reason` becomes its light's: named by `health`, not
  visible. PANEL.md's light paragraph says it. Checks: the settings' unit test of the hint; the panel's unit tests;
  his look in the app at the player's light with a recording that lacks a track.
- **A2. Every light is given its reason.** Problem: after A1 only the player's light has one. To do: each class that
  writes a light writes a hidden `reason` beside it, at the same place, with the text it logs, '' while green or gray:
  a stream's (`StreamMeter`: the rate measured against the rate asked), the IMU's (`ImuReadout`: bumped, with the
  tilt and roll off), the OAK4 device's (`DeviceReadout`: on the other link), a camera's (`CameraParts`: its parts'
  reasons, which `CameraStatus.reason` already joins), the rig's `camera` light (`CameraHealth`: each camera that is
  off, with its reason), `drops` (`PanelServer`, from `DropWarning`, whose tally keeps the stage with each count: the
  stages that dropped in the last 10 s, each with its count; UTILS.md follows), the window's and white_space's `output` (the rate against the rate asked). Checks: the unit tests of
  those classes, each for its reason set and cleared; his look in the app at one amber light of each kind.

## B. A flat view levels itself

Who owns it: the camera's geometry (`modules/camera/geometry`) decides where a levelled picture is cut; where a
panorama looks is the installation's, so white_space's.

- **B1. The OAK-D's flat view is cut around where the camera looks.** Problem: hd_trio's cameras, straightened, undo
  their tilt and roll and then cut the picture around `view_tilt` (0, straight ahead), whatever the camera's tilt
  (`warp_reprojection`, PERSPECTIVE: `centered_window(lens[0], out_size[1], view_tilt)`) **(seen)**. A camera tilted
  more than about 4° up asks for rows below its sensor, which come out black, bent into an arc by the wide lens
  **(seen in his run, the angle a deduction)**. The OAK4's flat view (`PerspectiveReprojection.fitted`) is cut from
  what the sensor saw. To do: `warp_reprojection`'s PERSPECTIVE window is centered on the tilt it undoes, not on
  `view_tilt`; it serves both placements, the PC's live and the device warp's at its open. The open log's frame line
  (`mount.py` `_window`) takes its window from the same place, not from a second `centered_window`. With
  `tilt_correction` off nothing is undone and the frame is as today. CAMERA.md's warp and tilt correction sections
  follow. Checks: the geometry's unit tests: at tilts of 0, 10 and 20° the
  sensor covers every row of the frame's center column (`frame_coverage`); his look in hd_trio at PC placement,
  tilting a camera.
- **B2. `view_tilt` is white_space's.** Problem: after B1 no flat view uses `view_tilt`, yet every app's
  camera has it on its panel and in its file, at 0 **(seen: deep_flow, low_flow, smile, hd_trio)**; only white_space
  sets it (16), for its panorama. To do: `view_tilt` leaves the OAK4's and the OAK-D's reprojection settings and is
  fixed structure white_space hands its cameras, as it hands `fov` and its projection; `TiltCorrection` and the
  OAK-D camera take it by constructor, 0 when not given. white_space's share of it into its cameras' reprojection
  settings goes, and `scripts/oak4_probe.py` stops passing it. The other apps' settings files lose the key. CAMERA.md,
  OAK4.md and WHITE_SPACE.md follow. Checks: the camera's, the oak4's, the oakd's and white_space's unit tests;
  white_space -sim shows its panorama as before.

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

- CLAUDE.md Settings: "A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it" (A1, A2)
- CLAUDE.md Naming: "Name a concept after what it is in the domain, and use that one term everywhere it appears" (`reason`, A1, A2)
- CLAUDE.md Composition and wiring: "Fix a problem where it is made, not where it shows" (B1)
- CLAUDE.md Composition and wiring: "Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from settings" (B2)
