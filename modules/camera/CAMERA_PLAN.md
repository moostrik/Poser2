# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by perception, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. Each app builds its own camera pipeline

Built (2026-12-05). Owed: Matthias's own look, when he next runs them, that deep_flow (live and fed) and low_flow
(CAMERA and PC) run as before; in the fed deep_flow run no depth or pose lost.

Rule: an app builds its camera pipeline from the camera's stages.

## B. Checks of the finished camera pipeline

- B1. The replay's pick. Problem **(deduction, 2026-11-30)**: replayed on the PC, the tracker may pick another player
  than the camera posed, because a recording kept no slots. Since 2026-12-03 recordings hold the camera's players
  **(site fact)**. To do: read what the recording stores per tracklet and for the players (`modules/recording`,
  `TRACKLET_FIELDS` and the players track) and what `replay.Camera` hands on. If the replay plays the camera's
  players, this step goes; else the fix is written here. A read, no run.
- B2. One measurement of the finished camera pipeline. Setup: fed through the probe at 50 fps with 3 players, pose
  model l and m, with and without the models beside the image, at the sustained and the default profile; about six
  runs of about a minute, 5 s between runs. Measured: the image's arrival on the PC in ms (against the fed runs
  before, l, 14.5 to 17.5 **(seen)**); the pose's arrival in ms (against the w8a16 runs before, l 29.4, m 20.8); the
  camera's CPU; 0 drops. The numbers go in `OAK4.md`. Qualcomm AI Hub lists RTMPose-m at 1.75 ms on this chip's NPU,
  against 4.1 to 4.6 ms a crop here **(research)**; no rebuild follows from it. The runs use the camera: only on
  Matthias's go and his word that the camera is free.

## Open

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

## Rules it touches

- An app builds its camera pipeline from the camera's stages
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names
- Leave 5 s between two runs on an OAK4; restarted sooner it can start wrong
- Put measured and derived numbers in tables, and name the configuration they assume
- A document describes what is built; what is not built is in the plan
