# The camera's plan

Who uses what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings,
`CameraHealth`) is read by every app and by perception, recording, tracker and render. The backends are each one kind
of camera, used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and
smile, `vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. The player's drops

Who owns it: the hand-over holds the pictures that wait for their capture's other tracks and counts what it drops; the
player knows why it starts a chunk: after the one that played to its end, or at a jump the user made.

- **A1. Pictures left waiting at a chunk's end are counted.** Problem: when one picture track of a camera ends shorter
  than its others, the others' last pictures wait in `FrameHandOver` for a track that does not come.
  `FrameHandOver.start` clears them without adding to `_dropped`, at a loop and at a next chunk that did not play
  beside the ending one **(seen)**; where it did (`follow`), they are counted at that camera's next capture **(seen)**.
  The recorder writes a capture whole, every picture track or none, so only a chunk cut short, by a crash or a full
  disk, has it **(deduction)**; its last captures then go missing at every loop and the panel's drop count stays 0.
  To do: `FrameHandOver.start` takes whether the chunk follows the one that played (`Player._start`'s `follows`); then
  the pictures still waiting are added to `_dropped` before they are cleared. At a jump (a seek, a scrub, a stop,
  another folder) they are cleared uncounted as today: the user's act, not a drop. Checks: the hand-over's unit test:
  a camera with two tracks, one a picture short, counts 1 at a following start and 0 at a jump.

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

- CLAUDE.md Concurrency: "A stage that drops an item shows the count to the user" (A1)
