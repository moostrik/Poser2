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

## B. The camera runs the PC's pipeline

Goal: the camera runs the PC's pipeline order on the device: it straightens the whole color frame, runs our YOLOv8n on
the straightened frame, cuts the crop (the box times 1.25 at 3:4, filled with picture) and runs the pose model on the
crop. What then differs from the PC is the pose model (Lite-HRNet against RTMPose) and the tracker (the device's
`ObjectTracker` against our SORT).

Each step is one commit, in this order.

- **B1. The crop's size leaves the settings.** Problem: the files of low_flow, hd_trio and white_space hold the older
  model's crop size, 192x256; every `main.py` sets the model's 288x384 over it before `initialize()`, so the files
  misstate what runs, and HD_TRIO.md repeats it **(seen)**. To do:
  - `output_width` and `output_height` go from `CropExtractorSettings`; `CropExtractor` gets each crop's size, its
    model's `width` and `height`, through its constructor: one (settings, width, height) per crop, the first the
    pose's. The settings object stays the key its callbacks are registered by. The class is the segmentation crop's
    too, so its size goes the same way. A save writes only the fields there are, so they do not come back **(seen:
    `to_dict`)**. Who reads and writes them, all **(seen: grep)**:
    - Written by the four `main.py`s, before `initialize()`: deep_flow, low_flow, hd_trio and white_space set the pose
      crop's from `pose.width` and `pose.height`, low_flow also the segmentation crop's from `segmentation.width` and
      `segmentation.height`. These lines go, and the sizes go into their `CropExtractor(...)`. hd_trio does not set the
      segmentation crop's: its 768x1024 comes from the settings files alone, equal to its segmentation's `EXTREME` in
      both **(seen)**; it now takes the segmentation model's, so the two cannot differ. Its pose crop's comment goes
      with its lines.
    - In the apps, read by `crop_extractor.py` only: `_roi` (the crop's aspect) and `_crop` (the crop's shape); their
      size argument becomes the numbers. The other `size` arguments and loop variables of `CropExtractor`
      (the four `add_*_callback`s, `_key`, `_cut`; `process`, `_due`, `_tell_asked`) are settings objects, named `settings`.
      `CropExtractorSettings`' docstring drops "the output's size" and no longer calls the class a size.
    - `scripts/model_benchmark.py` writes the pose crop's for white_space and hd_trio only, and reads them for the crops
      it times, so for deep_flow and low_flow it takes the files' size, low_flow's 192x256 **(seen)**. The write goes;
      every model is timed on crops of its own `width` and `height`. low_flow's pose numbers change by it
      **(deduction)**. Its docstring's "at the app's crop size" and README.md's line on it ("the startup settings file's
      resolutions, batch and crop size") say the crop is the model's size.
    - The tests: `test_crop_step.py` writes them (`crop_settings`, and the `max_players` test), `test_crop_extractor.py`
      takes their default, 384x512; both give the size to the constructor.
    - The settings files: the keys go from the `pose_crop` of deep_flow's, low_flow's and hd_trio's `studio.json`,
      hd_trio's `umu.json` and white_space's `public.json` and `studio.json`, and from the `segmentation_crop` of
      low_flow's and hd_trio's: nine pairs. A key left behind is logged as unknown and ignored **(seen:
      `update_from_dict`)**.
    - The documents: SETTINGS.md's "sets what it derives (a crop sized from the pose model)" becomes "sets what its
      launcher decides (`sim_enabled`)": no app derives a value there any more **(seen: the `main.py`s)**.
      HD_TRIO.md's "192 × 256" becomes 288 × 384.

  Check: each app's unit tests, with the two crop tests; one short -sim start each of low_flow (its pose and its
  segmentation crop) and white_space: it starts, and poses come, without errors in the log. Files: the settings files,
  the four `main.py`s, `crop_extractor.py` and its two tests, `model_benchmark.py`, README.md, SETTINGS.md, HD_TRIO.md.
- **B2. The pose crop pads as RTMPose was trained, in deep_flow and low_flow.** Problem: their `pose_crop` pads the
  player's box 10 % **(seen)**, where RTMPose is trained and run on boxes enlarged 1.25 (INFERENCE.md; MMPose's
  `GetBBoxCenterScale`, padding 1.25; DWPose's onnxpose crops the same). hd_trio keeps 10 % (Matthias, 2026-11-29);
  white_space has 0.25 **(seen)**. To do:
  - `pose_crop.padding` 0.25 in deep_flow's and low_flow's `studio.json`. The crop step cuts the box times
    1 + `padding`, so 0.25 is MMPose's 1.25 **(seen: `CropExtractor._cut`)**.
  - INFERENCE.md's padding line is right **(seen)** and stays. LOW_FLOW.md's limits say the pose comparison's
    numbers were measured at 0.1.
  - `segmentation_crop.padding` stays 0.1 in low_flow, whose view places the mask by the mask's own box
    **(seen: `ViewMask`)**. deep_flow's mask is made from the depth in the view's window, without the pose's box
    **(seen: `ViewLayer`, `ViewMask.guide`)**.

  It changes what is counted in the pose's box: a fixed point error is a smaller part of it, and the 1.14 times taller
  box lowers a speed in box heights by 12 % (`rest_speed`, the estimator's `jitter` and `max_deviation`), so deep_flow
  and low_flow may want tuning **(deduction)**. A recording's poses keep the box they were cut at **(seen:
  `RecordedPoses`)**. Check: deep_flow's and low_flow's unit tests; one short -sim start of deep_flow, with the padding
  read on the panel and the crop's box by eye around the tracklet's in the pose monitor (`PoseFrame.CAMERA`; on
  `PoseFrame.CROP` with `use_gpu_crop` on, as in the file, there is no image, as nobody puts a crop on the board
  **(seen: `set_crop_images`)**). Files: the two settings files, LOW_FLOW.md.
- **B3. The straightened lens is built from the real lens, at one place.** Problem: a straightened frame's lens, `K'`
  (`PerspectiveReprojection.intrinsics`), is the real one only where there is a tilt.
  - Without a tilt `mount_reprojection` builds it from a made-up focal, `max(width, height)` (4112d45b), and
    `straight_field` divides that out again at the reader (0b55b0ae) **(seen)**.
  - The color OAK4 takes its lens off the first NV12 frame's `ImgTransformation` (51f7db2b) **(seen)**. With device
    straightening (B4) the delivered frames are already warped, so the lens must be there before the first warp. The
    lens belongs to the camera, not to a frame.
  - `fitted` starts `K'` from the lens as the sensor has it, without swapping `fx` and `fy` for a quarter turn, so a real
    lens with `fx` ≠ `fy` loses the exact 90° turn **(deduction)**.

  B4 needs the straightened frame's real lens, and would otherwise need its own correction. To do:
  - The color OAK4 reads its lens from the device calibration at the open, before the pipeline is built
    (`_read_mount_calibration`), as the grey OAK4 and the OAK-D do: depthai's `CalibrationHandler.getCameraIntrinsics`
    at the delivered size (`delivered_size`), with the crop corners where the sensor mode needs them, as a full 3x3 with
    `fx` and `fy`. The grey OAK4's and the OAK-D's lens stays what `read_lens_calibration` returns today. Fed a
    recording, the lens is `clip_info.intrinsics`. Without one the camera has no lens, as today.
  - A live camera's lens is fixed for an open: the sensor mode, the crop and the size do not change during a run, so
    only the tilt updates its reprojection. A replay can switch recordings while running, so `TiltCorrection.update`
    also makes a new reprojection when the lens it is given differs from the one it was made from, with a tilt and
    without; today it does only when the tilt, the roll or the size changes **(seen)**, and `straight_field`'s ratio,
    which goes here, hid that. `_take_link` no longer clears the lens, and its `_update_correction` moves to after the
    lens is read, in `_open`. `_take_link` still clears the transformation and the depth's alignment, and the first
    frame still gives the transformation; `depth.set_lens` takes it with the calibration's lens.
  - Goes: the first-frame read in `_video_callback`, `_frames_bring_lens`. `fov_factory` and the lens' log line are
    written at the open.
  - `TiltCorrection.update` flips and normalizes the lens once, for tilt and no tilt. Without a tilt it is `fitted` by
    the mount alone.
  - `fitted` starts `K'` from the lens seen through the mount: `fx` and `fy` swapped on a quarter turn.
  - A camera without a lens (Vimba, webcam), and `replay.Camera` without a `TiltCorrection`, turn pixels
    (`mount_reprojection`): the reprojection says it has no lens, and `straight_field` gives NaN for it. So does
    `TiltCorrection` without a lens. `_handed_on` (`geometry/warp.py`) says it has no lens, instead of handing
    on its 1 px focal as one.
  - Mount 0 without a tilt stays None: the frame's own lens is the straight one.
  - Goes: `max(width, height)`, and the ratio in `straight_field`, which reads `K'` directly; its branch for a frame
    without a reprojection stays.
  - `test_a_mount_turn_keeps_the_lens_s_scale` (`test_reprojection.py`) tests the ratio and is replaced; the CAMERA.md
    line on the mount's turn says which lens it has.
  - Documents: "a color frame brings its own" changes in `_read_mount_calibration`'s docstring and
    `Oak4CameraSettings`'s (`oak4/settings.py`); OAK4.md's lines that take the lens from the first color frame (the
    depth's wait, `fov_factory`, "The color frame takes its lens from the camera", a fed recording's first frame).

  Check: unit tests in `modules/camera` (a quarter turn is exact with `fx` ≠ `fy`; without a lens the turn is the
  pixels' and it has no field; another lens at the same tilt, roll and size gives a new reprojection, with a tilt and
  without); one short deep_flow -sim start, the view by eye; one live open of the color OAK4, which
  compares the calibration's lens with the first frame's `getTransformation().getIntrinsicMatrix()` once: if they differ
  beyond rounding, the step stops there and reports. Whether the calibration's answer at the delivered size is the
  cropped, undistorted frame's lens is **(not known)** until then.
  Rules: "Fix a problem where it is made, not where it shows", "Inside a package, code that does the same is written once".
- **B4. The OAK4's color frame is straightened on the camera.** Problem: `DEVICE` is refused for the color OAK4,
  since its `Warp` node handles grey only **(seen: `check_placement` in `oak4/pipeline.py`, called by
  `oak4.Camera.__init__`, through `require_placement` in `camera/settings.py`)**. So the camera's models see the frame
  as the sensor took it, and the PC's see the straight one. `ImageManip` warps a frame by a 3x3 homography,
  `ImageManipConfig.addTransformPerspective` (9 floats) or `addTransformFourPoints`; the docs name no RVC4 or color
  limit, its NV12 input included, and `Backend.AUTO` is the GPU with the CPU as fallback, in our depthai 3.12.2 by
  default ([config](https://docs.luxonis.com/software-v3/depthai/depthai-components/messages/image_manip_config.md),
  [node](https://docs.luxonis.com/software-v3/depthai/depthai-components/nodes/image_manip.md), not tried). To do:
  - `check_placement` lets a color frame run `HOST` or `DEVICE`; a grey frame stays `DEVICE` only. low_flow's
    `studio.json` takes `"reprojection_placement": "DEVICE"`; deep_flow's stays `HOST`.
  - The homography is the host's own map. `TiltCorrection.update` (`geometry/tilt_correction.py`) makes the
    `PerspectiveReprojection` (`fitted`, `geometry/reprojection.py`; the rotation from `camera_rotation`: mount, tilt,
    roll), without a tilt by the mount alone (B3); the uploader reads its `map_homogeneous` (`source_mesh` in
    `inference/preprocessing/map_mesh.py`) **(seen)**. There is no 3x3 matrix in the code: the map is linear in the
    homogeneous straight point, so it is `H = K · R · K'⁻¹`, straight pixel to source pixel, with `K` the lens,
    `lens.intrinsics`, `R` `rotation` and `K'` `intrinsics` **(deduction from `level_rays` and `homogeneous`)**. A
    method of `PerspectiveReprojection` gives it, so the device and the PC use one map.
  - The mirror is in the matrix, last: `H · M`, `M = [[-1, 0, w], [0, 1, 0], [0, 0, 1]]` at the straight width `w`. The
    host counts edges (a frame of `w` px runs 0 to `w`) **(seen: `mesh_nodes`)**. `addTransformPerspective` may count
    pixel centers and may want source to straight, the inverse **(not known)**. A frame then goes on with no
    reprojection and `mirror` False, as the models already saw it mirrored: the uploader passes its tracklets as they
    are, and the joints' left and right are the model's own in the mirrored image, as on the PC **(deduction)**.
  - The pipeline: one `ImageManip` between the source (`add_camera` or `add_clips`) and every consumer, taking and
    giving NV12, the frame's type today, at the straight size (`mounted_size`), black outside. The tilt changes while
    running (`TILT_STEP`): the camera sends a new config to `inputConfig` when `TiltCorrection` makes a new
    reprojection. A config replaces the whole config **(docs)**, so each holds the matrix, the size and the type. A
    recording's frame is turned by its own reading, so the correction follows the reading before the frame is sent,
    where today it follows when it comes back (`_follow_clip`) **(seen)**; a recording already straight gets no warp.
  - What the host reads off the delivered frame: its transformation (`_transformation`, for the keypoints, the exposure
    region, the depth), from the first frame of an open **(seen)**. Its lens is the camera's, from the open (B3):
    behind the warp the frame's lens is `K'`, and `TiltCorrection` keeps the sensor frame's `K`. The keypoints take
    their own frame's transformation, since it changes with the tilt.
  - The recorder's `straightened` follows the frames (Matthias, 2026-11-29). Problem: it is one constructor value per
    run **(seen: `Recorder.__init__`, the five `main.py`s)**, which is wrong for -sim with `replay` at `DEVICE` and for
    a straight recording played at `HOST`. Each `CameraFrame` carries `straightened`, straightened when delivered, set
    by every camera backend and by `replay.Camera` from the chunk's info. The recorder writes a chunk's
    `ChunkInfo.straightened` from its first frame, as it does the lens and the mirror **(seen: `_write_metadata`)**.
    The constructor argument goes from `Recorder`, from deep_flow's, low_flow's, hd_trio's, white_space's and smile's
    `main.py`, and from `test_session_recorders.py` and `modules/recording/tests/recordings.py`. With `replay` on
    the PC plays and straightens a recording as before **(seen: `replay.Camera`)**.
  - The probe (`scripts/oak4_probe.py`): it feeds frames without readings, so they get the mount alone, and compares
    each frame back with the one sent **(seen)**. It sends the recorded readings, takes the placement as an argument,
    and at `DEVICE` writes with `--image` the frame back beside the PC's, `straight_image` of the frame sent.
  - Documents: CAMERA.md (the contract, the tilt correction), OAK4.md (the frame, tilt correction, the backend, fed a
    recording), RECORDING.md; `ReprojectionPlacement`'s docstring; `test_frame_flags.py`'s refusal test.

  Checked first, by the probe's `--recording` mode at 60 fps before the rest is built: what a full-frame warp costs on the device
  (rate, drops, latency, CPU, against `HOST`), and by `--image` that the straightened frame matches the PC's, at a tilt
  and with the mirror. The same probe shows whether a perspective transform gives NV12, its direction and pixel
  convention, whether a live config holds, whether the transformation carries the warp and its stamps and sequence
  numbers pass through, and whether the warp before the detector's downscale is harmed by the docs' limit on
  `ImageManip`s in series (hardware backends, downscaling).

  Decided (Matthias, 2026-11-29):
  - `DEVICE` with `CYLINDRICAL` on the color OAK4 stays refused: a cylinder is not a homography, and only white_space
    uses `CYLINDRICAL`, on the OAK-D **(seen: `apps/white_space/data/settings/setup/studio.json`)**.
  - `DEVICE` with depth on the color OAK4 is refused: device straightening would move the color frame off the depth it
    is aligned to. deep_flow, the only app with OAK4 depth, straightens at `HOST` **(seen: its `main.py`,
    `Camera(cam, cam_id=i, depth=cam.depth)`, and `setup/studio.json`, `reprojection_placement` and `depth_model`)**.
  - Both are raised in `check_placement` (`oak4/pipeline.py`), which `oak4.Camera.__init__` calls: it takes the
    projection and whether there is depth besides `color` and the placement, and names the refused pair.
    `require_placement` (`camera/settings.py`) raises the `ValueError` for a placement the camera does not run, and takes
    the set of those it runs, as the color OAK4 then has two; its callers are the OAK4, Vimba and the webcam **(seen)**.
  - Fed a recording, the lens `K` is the one the recording holds, `clip_info.intrinsics`, not the device's calibration:
    its frames were taken through that lens. It is known before the open, which waits for the clip info **(seen:
    `run`)**. A recording that holds no lens is turned by the mount alone, as today **(seen: `TiltCorrection.update`,
    `_frames_bring_lens`)**.
  - Live, `K` is the device's own lens, off its calibration, read at the open, before the first frame (B3).
  - The matrix takes `K` for the delivered frame's size, with `fx` and `fy` apart. The recording's is its frames' own,
    3x3 **(seen: `recorder.py` writes the frame's)**; the live one is the calibration's 3x3 at the delivered size (B3).

  Check: unit tests, the homography against `map_homogeneous` at the frame's corners and center, with mount, tilt, roll
  and mirror; a chunk's `straightened` is its frames', recorded live and from a replay; the probe above; one
  short -sim start of low_flow with `replay` off, the boxes on the player by eye.
- **B5. `TWO_MODELS` takes `DETECTOR`'s detector, and cuts its crop as the PC does.** Problem (the pose comparison,
  [LOW_FLOW.md](../../apps/low_flow/LOW_FLOW.md)): `TWO_MODELS` detects with the zoo's YOLOv6n at 512x288, the frame
  stretched about 43 % wider, where `DETECTOR` runs our YOLOv8n at 640x512 **(seen: `model_archives`)**; and it crops the
  detection's box without a margin, letterboxed **(seen: `POSE_CROP_PADDING`, `add_pose_chain`)**, where the PC cuts the
  box times 1.25 (B2), filled out to 3:4 with picture. So the pose comparison compared two detectors and two crops as well as two pose
  models. To do:
  - The detector, on the straightened frame (B4): `model_archives` gives `TWO_MODELS` the `PERSON_DETECTOR_ARCHIVE`;
    `add_detector` takes the size and the frame type from the archive, so its part of the pipeline does not change
    **(seen)**. The YOLOv6n has no other user **(seen)**: `DETECTOR_MODEL` and `DETECTOR_ARCHIVE`, their export and
    their line in `scripts/oak4_models.py` go; its `TWO_MODELS` line and import in `test_model_archives.py` change, and
    the comment over the archives in `models.py`, "TWO_MODELS YOLOv6", names YOLOv8n.
  - OAK4.md's "Pose chains" table is of the YOLOv6n and the letterboxed crop: its `TWO_MODELS` column is measured again
    by the probe below, and the text over it says when.
  - The crop (Matthias, 2026-11-29): the box times 1.25, filled out to 3:4 with picture, cut at the model's input size.
    The frame it is cut from is straight, so the crop is a plain rectangle. `FrameCropper.fromImgDetections` cannot cut
    it: its padding is a fraction of the frame, the same on both sides of every box **(seen)**. It is built of our own
    nodes, in the shape of `fromImgDetections`: a `Sync` of the frames and the detections, one `Script` of ours, and an
    `ImageManip` whose `inputConfig` waits for its message. For each detection of a synced pair the Script sends the
    frame and an `ImageManipConfig` with its crop rectangle (the box times 1.25 about its center, grown to the model's
    aspect in the frame's pixels, so the output needs no bars), the model's input size, its frame type, and the
    detections' timestamps and sequence number, as `fromImgDetections`' Script does **(seen)**. `FrameCropper` is no
    longer used; `POSE_CROP_PADDING` becomes 0.25, low_flow's PC padding (B2), in the PC's meaning (the box times
    1 + padding). The rectangle's
    arithmetic is a pure function, its source put into the Script, so a unit test runs the code the device runs. Both
    the function and the Script's source sit in a new file, `oak4/pose_crop.py`; `add_pose_chain` makes the nodes. The
    resize mode is `STRETCH`: the rectangle has the model's aspect already, so nothing is cut off, barred or distorted
    **(deduction)**, where `LETTERBOX` today bars it.

  Not known until the probe: what `ImageManip` fills where the rectangle leaves the frame (the PC pads black).

  Check: unit tests, with the crop's rectangle against `Rect.zoom` and `Rect.aspect_fill` (`modules/utils`), which the
  PC cuts by **(seen: `CropExtractor._cut`, `_roi`)**, on the same boxes; the probe's
  `--recording` mode at 60 fps with `TWO_MODELS` (fed, the OAK4 over USB), on a stretch without a player and one with, its `--image`
  by eye; then, after B2 and B4, all three ways of the pose comparison (`PC`, `ONE_MODEL`, `TWO_MODELS`) run again on both recordings,
  as its numbers were measured at padding 0.1 and its distances are in % of the PC's crop, so they do not compare
  **(deduction)**; the tables and limits in LOW_FLOW.md are updated, and `TWO_MODELS`' boxes compared with the PC way's
  by source frame: they should match closely, as the detector and its frame are the same **(deduction)**. `TWO_MODELS`
  then differs from the PC in the pose model and the tracker; the tracker shows while a player moves in the window, as
  the PC cuts at its tracker's predicted box and the camera at the detection **(deduction)**. Rules: "Fix a problem
  where it is made, not where it shows", "Remove obsolete pathways instead of leaving parallel legacy ones".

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
- Only the tracker ends a player
- A stage treats a missing value the same whatever its cause
- A stage inside the data pipeline has its own thread only when it blocks or would hold up the others
- Name public data-flow methods by execution timing
- Prefer a description for every field and panel shown to the user
