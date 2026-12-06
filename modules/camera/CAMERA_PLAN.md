# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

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
