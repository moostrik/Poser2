# The camera's plan

The camera package held up to the rules (2026-11-14, the apps' plan F; again 2026-11-21 and 2026-11-22). Who uses
what, from the code: the contract (`CameraSource`, `CameraFrame`, `CameraTracklet(s)`, the settings, `CameraHealth`)
is read by every app and by inference, recording, tracker and render. The backends are each one kind of camera,
used now by the apps that have it: `oakd` by white_space and hd_trio, `oak4` by deep_flow, low_flow and smile,
`vimba` and `webcam` by smile. That is general code with one user, which stays.

**(seen)** is read in the code, **(deduction)** inferred.

## A. The IMX378's lens in its 1080 and 4K modes

- **A1. The intrinsics are asked for the part of the sensor the mode reads.** Problem: `read_lens_calibration` asks the factory
  intrinsics at the mode's size (`getCameraIntrinsics(socket, 1920, 1072)`), which scales the full sensor's width
  to the frame **(seen)**. The IMX378's 1080 and 4K modes read the middle 3840 of its 4056 columns, so the focal
  the warp takes is about 5 % short: the frame spans about 92° where the open log says 97°, players are about
  5 % larger than `fov` says, and straight lines bow slightly toward the edges **(deduction; no IMX378 was
  attached)**. hd_trio on location runs this mode (umu.json: color, `P1080`, square, `fov` 95; its OAK-1 W units
  are deployed there) **(seen)**; with the nominal lens before, the same error was about 3 %. To do: each sensor
  mode names the part of the sensor it reads, and the intrinsics are asked for that part (the call's crop
  corners), so the focal and center are the mode's own. Checked at hd_trio's first open on location with this
  code: each unit's `lens:` line reads about 92°, and a straight edge stays straight from side to side, which
  also shows whether this lens is equidistant as the White Space ones are (measured on those four only). Rule:
  "Fix a problem where it is made, not where it shows".

## D. The camera runs the PC's pose model, and both chains are timed per step

- **D1. `TWO_MODELS` runs RTMPose-l at 288x384.** Problem: `TWO_MODELS` poses with Lite-HRNet 192x256, the PC with
  RTMPose-l, so a timing of the two chains compares two pose models **(seen)**. The PC runs
  `data/models/rtmpose-l_384x288_fp16.onnx`, its head's two norms in FP32, made from `rtmpose-l_384x288.onnx`
  (`inference/pose/settings.py`) **(seen)**. To do:
  - `hubai-sdk` in the `oak4` install group, if `uv lock` resolves it beside depthai 3.12.2 and the GPU stack **(not
    known; it is not installed)**. A new `scripts/oak4_compile.py` compiles the FP32 original for RVC4 through HubAI:
    `client.convert.RVC4` with `FP16_STANDARD`, which takes no calibration images (Luxonis's docs), private, batch 1,
    the ImageNet mean and std over the BGR crop. The FP32 file and not the PC's, as the conversion makes FP16 itself;
    the two graphs have the same nodes but for 11 `Cast`s **(seen)**. The key is read from
    `HUBAI_API_KEY` by name and never printed or logged. The archive, `rtmpose_l_384x288_rvc4.tar.xz`, goes in LFS
    as the person detector's does, so only a compile needs the key.
  - `add_pose_chain`: a plain `dai.node.NeuralNetwork` on the archive in place of `ParsingNeuralNetwork`, as
    depthai-nodes has no SimCC parser **(seen)**; its `NNData` goes to `GatherData`, with its stamp and its crop's
    transformation, both of which `NNData` carries **(seen: the API; that the node fills the transformation is not
    known)**.
  - The decode: one function. `decode_simcc` moves from `modules/inference/pose/decode.py` to `modules/pose`, which
    both packages may import: it loads only settings and utils, no camera and no torch **(seen)**, and the camera cannot
    import inference, which imports it. Its tests, now in `test_pose_estimator.py`, move along. `keypoints_in_frame`
    takes the decoded points, and the output names and layout are checked against the archive, as SNPE may reorder them **(not known)**.
    `_poses_callback` decodes on the PC's CPU, as the PC does.
  - Lite-HRNet goes: `TOP_DOWN_MODEL`, `TOP_DOWN_ARCHIVE`, their fetch in `oak4_models.py` and their test, its score
    threshold, and the comments and docstrings that name it. The measured `TWO_MODELS` tables in OAK4.md and LOW_FLOW.md
    stay, labeled Lite-HRNet, until a measurement replaces them.

  RTMPose-l is the camera's baseline whatever its speed: its rate and latency are measured and reported, not a gate.
  Not known: whether FP16 on this chip overflows in the head's norms, which the PC keeps in FP32; and the speed.

  Check: unit tests (the moved decode, `keypoints_in_frame`, the model names), `tests/test_layering.py`, pyright. One
  compile, reported with its size and time. The probe, fed `20261112-130105_show_v2` from frame 600 at its recorded rate over USB,
  `DEVICE`, `--swing 5`, 3 s and then 10 s, reporting the frames back, `dropped_clips`, and the frames with
  boxes that lack keypoints beyond `GatherData`'s losses (OAK4.md). The points
  scored 0.5 or more on the same 16 compared frames, against the PC's RTMPose-l on the PC's own crop of the same box:
  within about 2 % of the box's height at the median **(deduction, as a limit)**; a farther one or NaN is a norm
  overflowing, and the step stops and says so.
  Rules: "Inside a package, code that does the same is written once", "Remove obsolete pathways instead of leaving
  parallel legacy ones".

- **D1b. The NaN is fixed where it is made.** Problem: built and run on 2026-11-30, RTMPose-l in FP16 on the
  camera gives NaN scores on 16 of 16 compared players, and its finite points lie a median 58 % of the box's height
  from the PC's, so `TWO_MODELS` poses are unusable **(seen)**. `NNData` hands FP16 back exactly **(seen)**. The FP32
  model on the PC passes FP16's limit of 65504 at no node on those 16 crops; its highest is the first norm's sum of
  squares, `ReduceSum_273`, at up to 64476 **(seen)**, so an overflow in the graph's own values does not explain 16
  of 16 **(deduction)**. Unnormalized or twice-normalized pixels give sums of 2e12 and more on every crop **(seen)**,
  and the archive names no mean or scale while its DLC holds a `normalized_input` tensor **(seen)**; whether the
  camera normalizes the crop none, once or twice is **(not known)**. To do:
  - Split model from input: the probe feeds the 16 crops, cut and normalized on the PC as the PC's `PoseEstimator`
    does, straight into the archive's `NeuralNetwork` on the camera, and compares its `simcc_x`/`simcc_y` with the
    FP32 model's on the PC.
  - If they match, the fault is in the camera's crop chain (`pose_crop.py` to the network): its pixels are dumped
    for the same frames and compared with the PC's crop, and the normalization is done exactly once, where the
    archive expects it. Fixed there.
  - If they do not match, the fault is the compiled model: the compile states the mean and scale explicitly, and the
    first norm, at 1.6 % under FP16's limit, is rewritten to divide its input by a constant before the square and
    multiply the result back (same value in exact arithmetic), in `scripts/oak4_compile.py` before the upload.
    Recompiled private on HubAI as in D1. If the outputs still differ, the step stops and reports the first output
    that differs.
  - The PC's model stays as it is.

  Check: the 16 fed crops' outputs on the camera within FP16's rounding of the PC's FP32 outputs; then D1's check,
  unchanged: the fed run on `20261112-130105_show_v2`, no NaN, the points within about 2 % of the box's height at the
  median on the 16 compared frames. D1 and D1b are committed together, as D1 alone gives unusable points. Rules:
  "Fix a problem where it is made, not where it shows".

- **D2. Both chains are timed per step, in one measure.** Problem: no run gives the two chains' steps side by side: the
  probe gives the camera's arrivals only, and LOW_FLOW.md's latencies are of whole chains, at 50 fps, with two pose
  models **(seen)**. The steps, each as its duration and as its arrival from the frame's send, median and p95:

  | Step | PC, straightened at `HOST`                       | Camera, straightened at `DEVICE`               |
  |------|--------------------------------------------------|------------------------------------------------|
  | Warp | `ImageUpload`'s kernel (NV12 to RGB, the warp)   | `color_warp.py`'s `ImageManip`s                |
  | YOLO | `PersonDetector`, YOLOv8n 640x512, FP16 TensorRT | `DETECTOR`'s YOLOv8n 640x512, INT8             |
  | Pose | `PoseEstimator`, RTMPose-l, FP16 TensorRT        | RTMPose-l, FP16 (D1)                           |

  The two YOLOv8n differ in precision **(seen: the archive, the engine)**. The pose steps run on different boxes:
  the PC's crop is the tracker's predicted box and does not wait for YOLO, the camera's is YOLO's own and does
  **(seen)**, so the camera's pose arrival holds its YOLO time and the PC's does not. The camera's pose and YOLO hold
  their crop and scaling, as the PC's hold theirs, except the PC's crop (`CropExtractor`), reported on its own line.

  The existing stamps, reused:
  - PC: `PersonDetector` and `PoseEstimator`'s timers (`Person Detection`; `Pose Estimation`, the model with its batch,
    copy back and decode) and `SerialUploader`'s (its upload and `Wait upload finished`), read with
    `PerformanceTimer.add_sample_callback`, which hands every sample, so p95 is of the samples. The callbacks' moments
    less the frame's stamp give the arrivals: the uploader's finished image callback (the GPU done), `add_detection_callback`,
    `add_pose_set_callback`. Each frame's stamp is its send, through the camera, as fed.
  - Camera: the probe's per-stage arrivals: the frame's, the boxes' and the keypoints' at `KeypointJoin` (`HalfTimes`).

  Missing, to add in the probe only, no timers in the pipeline:
  - The PC's warp on the GPU: a pair of timed CUDA events around `ImageUpload._upload_kernel`, wrapped by the probe.
    The upload's timer covers the copy and the launch, not the kernel's run **(seen)**.
  - The camera's durations: depthai 3.3 and later keep them per node (`enablePipelineDebugging` and
    `getPipelineState().nodes().detailed()`: per node the time in the main loop, its waits for input and its sends
    **(seen: the API)**). A node's own time is the main loop less those two **(deduction)**, and whether the RVC4 fills
    them for `ImageManip`, `DetectionNetwork` and `NeuralNetwork` is **(not known)**. It slows the pipeline
    **(deduction)**, so the durations come from one run with it and the arrivals from one without. If it does not fill
    them, only the camera's arrivals are reported and its durations are marked not measured.

  To do: the probe gets `--pc`, which puts the PC's stages on the fed frames (`HOST`, `model_chain` `OFF`, `SerialUploader`,
  `PersonDetector`, the tracker, `CropExtractor`, `PoseEstimator`, wired as low_flow's `main.py`, without its other
  stages and without the render), so both chains are fed by `RecordingClips` and stamped alike. Its numbers are the
  chains', not the app's: without the render and the segmentation the PC's GPU is otherwise idle, which the report says.

  Check: three fed runs, `20261112-130105_show_v2` from frame 600, at its recorded rate over USB, `--swing 5`, 3 s and then 10 s:
  PC; camera `TWO_MODELS`; the camera again with pipeline debugging. The table of both chains goes in OAK4.md, with
  `DETECTOR`'s YOLO taken from the camera's `TWO_MODELS` run, and the frames with a player apart for YOLO and pose.
  Rules: "Prefer the design with the lower latency, measured in the context of the app", "Read `time.perf_counter()` for
  every stamp and duration".

## Open

- deep_flow's motion smoothing to be retuned by eye: since the view takes the frame's own lens (0b55b0ae) its x/y
  metres are about 1.66x larger live, and the 1€ smoothing opens on the larger of the x/y and z speeds, so its
  `z.rest_speed` and `z.halving_speed` sit differently against the x/y motion (Flow Fluid3D, 2026-11-28)
  **(deduction)**. The view's metres themselves are exact **(seen: checked level and at 30° tilt)**.
- deep_flow's view metres against a measured distance: not checked. The view takes the field of the picture it
  shows, which the IMU's tilt correction fits to the frame: 108.7° live on 2026-11-28 and 82.2° on the
  20261112-125832_measure_v2 replay, where the lens gives 79.4° and the settings said 80 **(seen)**; the live camera
  then reads about 30° from level **(deduction from the fitted picture)**.
- The OAK4 is to run standalone, as an OAK App **(site fact)**. Depth alignment then needs a home: `ImageAlign` is
  the only alignment on the camera and fattens near objects ([Depth](oak4/OAK4.md#depth)), and its firmware cannot be
  changed. The options are to keep sending raw depth with its `DepthAlignment` to a PC that runs `DepthAlign`, or to
  run the same reprojection as a host node on the camera's CPU, whose speed for 144,000 points a frame has not been
  measured. A Script node is too slow for it **(deduction)**. Nothing to do until the OAK App is planned; its first
  step then is that measurement.
- The comparison of low_flow's producers of poses ([LOW_FLOW.md](../../apps/low_flow/LOW_FLOW.md)): live, one sanity
  check of about 30 s, once a player is there.
- The same comparison with more players (2 and 3), by Matthias's word.
- A grey OAK4's device warp does not start on RVC4, so it delivers no frames (OAK4 Pro W, depthai 3.12.2:
  "Unsupported interpolation type: -1" without an interpolation, "WRAP: Assert (hWarp != NULL)" with BILINEAR)
  **(seen)**; no app runs one. Grey with depth waits for it: a grey OAK4 with depth drops every depth frame, as `DepthFrames`
  takes the lens only from an NV12 frame **(seen)**; the depth is to be aligned to the grey frame from its own
  intrinsics (Matthias, 2026-11-27), checked by an OAK4 probe in grey with depth: depth frames arrive,
  `dropped_depth` stays 0. The grey OAK4's Straighten (its `warp` group, `oak4.Camera(warp=...)`) and its factory
  lens (the IMX586's `fx` as the equidistant focal, checked by its open log **(deduction)**) are built but not run
  on a device.
- white_space's seams with each unit's own lens, compared by eye with the shared lens before (Matthias). Unit F124's
  lens reaches 61.3° left of its center, so at `fov` 127 its left edge near the horizon is about 22.5 px black
  (open log, 2026-11-27) **(seen)**; whether that shows at its seam, and whether `fov` or the overlap answers it,
  is open.

- A camera whose device stores no lens (Vimba, webcam) hands on its frames without one **(seen)**; smile needs
  only their picture. When an app needs geometry from such a camera, its lens is typed once in that camera's own
  settings, from the lens's datasheet or a calibration, and travels with the frame as an OAK's does.

## Rules it touches

- A stage hands on its items in capture order
- A stage that drops an item hands on its result as missing
- A stage that drops an item shows the count to the user
- Inside a package, code that does the same is written once
- Fix a problem where it is made, not where it shows
- Keep settings files in sync with code changes
- Remove obsolete pathways instead of leaving parallel legacy ones
- Use no synonyms for one concept across modules; when a term changes, rename it everywhere in the same change
- Name a concept by its textbook word, and use that one word everywhere the concept appears
- Similar things share the noun and differ by a qualifier
- Update all affected call sites in the same change
- The same setting has the same name on every camera
- A setting that several cameras have is written once
- A camera's pipeline holds only the stages its settings ask for
- A camera refuses a sensor mode its sensor does not have
- A camera is agnostic of the stages before and after it
- A thread's loop catches an exception per item, logs it and goes on with the next
- Log exceptions with context; never fail silently
- Clean up in an explicit stop or teardown, never in `__del__`
- A thread that waits for a moment waits on a `utils.Waker`
- Settings connect the user and a component, not two components
- Downstream of the camera, take time from the frame or the tick instead of reading a clock
- Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from
  settings
- A package is one thing, and its name is that thing
- Its `__init__.py` holds what other packages use
- Its files each hold one class or one subject, named after it
- Its tests sit in its `tests/` folder
- A docstring says what the thing is
- Keep `Field` descriptions to one short line of panel text: what the value is and its unit
- Mark anything not verified in code
- A document describes what is built; what is not built is in the plan
- Stamp a frame or tracklet message once, where the backend hands it over, with its moment of capture where the
  device reports one, else its arrival
- `oak_device/` holds only code that reads the same on depthai 2 and depthai 3
- The OAK-D gets no new stage on its device
- Prefer a PC stage for every stage a camera runs on its device, depth aside (low_flow's `CAMERA` goes against it on purpose, to compare)
- Use the terms in `.claude/rules/glossary.md`
- Use a `Protocol` for what a consumer needs from a collaborator
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names
- The parts of one capture carry one stamp
- Prefer the design with the lower latency, measured in the context of the app
- Read `time.perf_counter()` for every stamp and duration
- Only the tracker ends a player
- A stage treats a missing value the same whatever its cause
- A stage inside the data pipeline has its own thread only when it blocks or would hold up the others
- Name public data-flow methods by execution timing
- Prefer a description for every field and panel shown to the user
