# Inference

The camera frames on the GPU and the models that run on them. An app's cameras hand their frames to an uploader,
which puts them on the GPU once; the crop step cuts each player's box from those images, and the model workers run
on the crops or the whole images, each on its own thread and CUDA stream. The upload and the models are one package:
every app uses them together, and the crop step and the detectors read the upload's images. What is not built is in
[INFERENCE_PLAN.md](INFERENCE_PLAN.md), the models' times in [TIMING.md](TIMING.md); how the threads of an app hand
on is in [INPUT_THREADS.md](../flow/INPUT_THREADS.md). **(deduction)** marks what is inferred.

No code in the package is one app's: the face model is smile's alone, the segmentation hd_trio's and low_flow's,
`RecordedPoses` deep_flow's and low_flow's, but each is general code with one user, as the camera's backends are.

## The parts

`preprocessing/` makes the input ready for the models, the upload and the crop step; `engine/` holds what the
models share; each model has its package; the inference frame and its join, which come after the models, sit at the root.

| Part                                 | File                                                | Its thread     | Does                                                               |
|--------------------------------------|-----------------------------------------------------|----------------|--------------------------------------------------------------------|
| `SerialUploader`                     | `preprocessing/serial_uploader.py`                  | its own        | each frame of one camera onto the GPU, the moment it comes         |
| `CameraSync`, `BatchUploader`        | `preprocessing/camera_sync.py`, `batch_uploader.py` | its own, each  | several cameras' frames of one moment, as one set, onto the GPU    |
| `TrackletStraightening`              | `preprocessing/tracklet_straightening.py`           | its reader's   | tracklets, the camera's crops and poses straightened as their frame |
| `ImageUpload`                        | `preprocessing/image_upload.py`                     | the uploader's | the GPU work both uploaders share                                  |
| `DepthAligner`                       | `preprocessing/depth_align.py`, `cuda_kernels.py`   | the uploader's | the depth moved onto the color's view                              |
| `Inference`                          | `inference.py`                                      | its own        | each image set and the players: a frame each, their boxes, the crops |
| `CropExtractor`                      | `preprocessing/crop_extractor.py`, `crop.py`        | inference's    | every player's box cut at every size, in one pass                  |
| `PoseEstimator`                      | `pose/`                                             | its own        | RTMPose, 17 points a player                                        |
| `CameraCropJoin`                     | `preprocessing/camera_crop_join.py`                 | its own        | the PC's pose crops at the boxes of the camera's                   |
| `CameraPoseJoin`                     | `pose/camera_pose_join.py`                          | its own        | the poses with the points of the camera's own pose model           |
| `RecordedPoses`                      | `pose/recorded_poses.py`                            | its own        | the poses recorded with the video, played back in -sim             |
| `Segmenter`                          | `segmentation/`                                     | its own        | Robust Video Matting, a mask a player                              |
| `PersonDetector`                     | `person/`                                           | its own        | YOLOv8n, the players' boxes on the PC (the PC detector, inference's last model) |
| `FaceDetector`                       | `face/`                                             | its own        | SCRFD and the 106 landmarks, the faces (smile)                     |
| `ModelWorker`                        | `engine/model_worker.py`                            | its stage's    | the four workers' base, a `utils.Stage`                            |
| `Engine` (`OnnxEngine`, `TrtEngine`) | `engine/`                                           | the worker's   | a model file run on GPU tensors, ONNX Runtime or TensorRT          |
| `InferenceFrameJoin`                 | `inference_frame_join.py`, `inference_frame.py`     | its own        | an image and the results of one moment, as an `InferenceFrame`     |

## The inference stage

`Inference` (`inference.py`) is the data pipeline's inference stage, and the pose pipeline's frame source: the poses
come out of it, whoever makes them, and with their set's capture times by camera (`add_pose_set_callback`), so
an empty set names its images too. What makes the crop step's poses into poses with points is a producer
(`PoseProducer`): the pose model, the recorded poses, the camera's. The app makes the one its `pose_producer` names, and
adds its `submit` to the crop step's set callbacks; white_space and hd_trio have the pose model only. The tracker's callback latches each slot's newest tracklet (`set_tracklets`); an
uploaded image set (`submit`, the uploader's snapshot callback) is queued for its own thread (`utils.Stage`), which
makes a `Frame` per slot whose camera is in the set, and hands the frames and the set to the crop step. At most `WAITING` sets wait; beyond that
the oldest is dropped, counted in `dropped`, and goes on in its place with every image None, so the models hand on
their results (NaN points, masks and crops None) in capture order.

- Its slots are `max_players`, keyed by the tracker's `track_id`; a key at or above it produces no pose and is
  logged. The per-camera tracker's apps hold `max_players` = its players per camera × `num_cams`.
- Only the tracker ends a player: a slot goes on as long as the tracker hands it on. A player the detector dropped keeps
  being cropped at their last box, so a missed detection neither interrupts their pose nor resets the filters
  downstream. With `InferenceSettings` (deep_flow, low_flow) that lasts until the tracker ends them, its `lost_timeout`
  the one timeout, as on the camera. `BoxPredictionInferenceSettings` (white_space, hd_trio) judges freshness here too:
  past `detection_timeout` their box is NaN, so they are cut from
  nothing and go on with NaN points until then. It is not set below a few frames: a fresh
  detection is already some milliseconds old when its image is cropped, so at 0 nobody would be posed.
- A player the tracker has lost keeps being posed: the pose crop is cut around all the points of their last pose
  (`pose_box`), or at the tracker's frozen box where there is none, plus the padding, as on the camera
  ([OAK4.md](../camera/oak4/OAK4.md#pose-chains)). The stage tells the crop step who is lost and since when they are a
  player; the producer hands its poses back to it (`set_last_poses`). In low_flow and deep_flow; the segmentation's crop
  stays at the tracker's box.
- The tracker's boxes come late: a box is measured on an earlier image than the one it is cut from. An app whose
  detector falls behind its images takes `BoxPredictionInferenceSettings` (hd_trio, white_space). With its
  `box_prediction`, each player's box is predicted to the image's capture time by a Kalman filter on the tracker's
  boxes, each at its own capture time ([`utils.BoxKalmanFilter`](../utils/UTILS.md#box-prediction)), which takes
  the box as it comes, in fractions of the frame. `jitter` and `level` are its noise, counted in the box's size;
  the `nis` readout, the mean over the boxes of the last second, is 1.0 on a still player when `jitter` fits. A
  new player on a slot (another `created_at`) starts a new filter. Without it the tracker's latest box stands.
  hd_trio predicts; white_space has it off. This is the one place the box is predicted: the pose pipeline hands it on
  as it is.
- A camera that runs the pose model itself (OAK4) cuts its own pose crops and hands its poses over in a message of their own
  ([the camera's poses](#the-cameras-poses)).
- A tracker annotation (`TrackerAnnotation`) adds `BBoxAzimuth` from its `world_angle`, and `Distance` from its
  `zone_distance` when that is a reading.
- With the PC detector (a `PersonDetector` given; white_space and hd_trio build it when its `enabled` is on, INIT, live
  and in playback, deep_flow and low_flow unless the poses are the camera's, and no model is loaded without it), the detector is the last model: after the
  crops, each image of a set that is due goes to it (a None image of a dropped set to none), on the same upload and in submission order
  behind the crop models. A set is due every `interval`-th time, shifted by `offset`, by the stage's one count of its
  sets, dropped ones included, which the crop step reads too. A set that is not due sends the detector and the tracker
  nothing: no miss, and the track's `age` stands still, so `age_filter` counts detector runs. deep_flow alternates
  (`interval` 2, `offset` 1, the pose crop's `interval` 2): the pose runs on one frame and the detector on the next,
  and a pose's box is that of the frame before it, as when the detector runs on every frame. A recording made so holds
  tracklets on every other frame and poses on the ones between. The detector's boxes serve the images after this one, through the OC-SORT tracker
  ([TRACKER.md](../tracker/TRACKER.md#the-oc-sort-tracker)) and the host tracker, so no image waits for detection; they
  come late as a camera's do. Its input size is the pipeline's, which the app passes it (`Resolution`). Whether ONNX
  Runtime and TensorRT honour a CUDA stream priority, which could put the crop models before it on the GPU as well,
  is not checked.

## The camera's poses

With an OAK4 that runs a pose chain, live or fed, the camera's crops decide the poses: which frames are posed, whom, and
in which box. Two joins bring them together.

`CameraCropJoin` (`preprocessing/camera_crop_join.py`) takes the camera's pose crops, one message a frame, which come
ahead of their points (`CameraCrops`), and the uploaded images. Each frame's crops go on to a crop step of its own as
poses whose box is the camera's, straightened as their image unless marked straight already, which cuts the PC's pose crops there as they are: no
padding and no interval of its own, as the camera's boxes have both.

- A frame's crops wait for the image of their capture, or for a later one, which says it never comes: then they go on
  with their image None, as the camera has posed them all the same.
- An image whose crops never come, as a later frame's have, goes on with the players of the frame before, missing (NaN).
  The camera counts it (`dropped_crops`). A frame it does not pose, by the `interval`, makes no set.

`CameraPoseJoin` (`pose/camera_pose_join.py`) takes the crop step's poses and the points the camera's pose model
found in the same capture, the camera's own message of them (`CameraPoses`). Only the crop's box says where the points lie
in the crop, so they are put in that box, where the PC's pose model would put its own.

- A pose's points are those of its slot, the pose's `track_id`, in the message of its capture, straightened as their frame,
  unless marked straight already, with a `TrackletStraightening` of its own, as `CameraCropJoin` straightens its crops.
  Crops and poses not marked of a camera without frames yet go on empty, counted in the joins' `dropped`.
- A frame's poses come later than its crops, so a pose waits for the
  message of its own capture, or for a later one, which says it never comes. The camera sends one for every frame, empty
  for one it does not pose, and counts those that do not come (`dropped_poses`). A set of several cameras goes on whole,
  once each of its cameras has its message or a later one; an empty set goes on in its place.
- A pose goes on with the points of its slot, a lost player's too, normalized to its box, and with NaN points without
  a message, a pose of its slot in it or a box.
- After a lost id the player keeps the points of the crop around their last pose, up to the per-camera tracker's
  `lost_timeout`, as it holds the player on the lost id and takes no new one until then.
- The tracklet's box stays the tracker's, and the segmentation's crops are the inference stage's, at the tracker's box;
  in deep_flow, without a segmentation, its crop step has no crops and cuts nothing.
- The submits queue for its own thread. Past 16 waiting sets the oldest goes on with the points that came, counted in
  `dropped` (`CameraPoseJoinSettings`).
- A replay plays them from the recording's poses track, as at `RECORDED`, on its recorded tracklets; a recording without
  that track gives NaN points.
- low_flow and deep_flow take them with `pose_producer` `CAMERA`, low_flow to compare with the PC's model, deep_flow in
  `setup/camera.json`, against "Prefer a PC stage for every stage a camera runs on its device" on purpose.
  `pose.enabled` does nothing unless `PC`.

`pose_producer` is the one choice of where the poses are made; all that goes with it follows
(`pose/producer_type.py` of each app): the camera's model chain, the PC detector, where the models' frames are
straightened, and who picks the players.

| `pose_producer` | Live or fed ([OAK4.md](../camera/oak4/OAK4.md#fed-a-recording)) | -sim on `replay.Camera`                       |
|-----------------|-----------------------------------------------------------------|-----------------------------------------------|
| `PC`            | no chain, the PC detector and the PC's model                    | the same on the replayed video                |
| `CAMERA`        | `TWO_MODELS`, `CameraCropJoin` and `CameraPoseJoin`             | `RecordedPoses`, on the recorded tracklets    |
| `RECORDED`      | as `PC`, with one warning                                       | `RecordedPoses`, on the PC detector's players |

## From the frame to the model

No thread waits for the GPU between the upload, the crop and the model. Each step queues its work on its own stream
behind an event of the step before, and hands its results on with an event of its own, which every reader in the
package waits on (`Stream.wait_event`) before it reads. A reader outside the package gets its items finished: a GL
reader cannot wait for a CUDA event on the GPU, its PBO copy's unmap would hold the GL thread instead
(`modules/gl/texture/tensor.py`, `_update_with_pbo`). A producer with readers on both sides calls the ones in the package
first, then waits for its stream and calls its finished callbacks, so none in the package waits for it; a tensor read on a stream other than the one that made it is marked there
(`record_stream`), so the cache does not hand its memory out again before that stream has run. PyTorch's streams run
in any order unless they are synchronized so
**(site fact: [CUDA streams](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams))**.

- The uploader hands each image on as a `GpuImage` with its `ready` event, and as an `ImageSnapshot`: each
  camera's image, their capture times, the event (`preprocessing/source.py`). Then, for the readers outside the
  package, it waits for its stream and hands the images and the depth on written (`add_finished_gpu_image_callback`,
  `add_finished_gpu_depth_callback`), only when such a callback is registered. The readers in the package are queued
  before that wait, so none of them waits for it. A wait that fails is logged, and the finished callbacks get the item
  as dropped, as the crop step's do.
- The crop step takes the frames with the snapshot they are for, from the inference stage, and cuts from exactly
  those images at each size it was made with (the pose model's, and where a segmentation runs, its own), from one box
  per player. A size's padding is one value for both axes: the crop is grown to the output's aspect, which
  recomputes one axis from the other, so only one padding counts, the height for a narrow (standing) box, the width
  for a wide one (arms out, crouching); RTMPose was trained on boxes padded by 0.25, scale-jittered around that. A
  crop larger than the output is scaled down antialiased: plain bilinear would sample only a 2x2 neighborhood of each
  output pixel and alias. All sizes share one `crops_ready` event; each size has its own callbacks, and its finished callbacks
  for readers outside the package, called after the crop stream has run. It cuts the inference stage's
  box, so it runs on that stage's thread, not in the upload. A size is cut
  every `interval`-th set, by the inference stage's count (the pose's every other frame, the segmentation's every frame), the first one, with a
  `CutChoice`, for the cameras that says in place of it (a replay's recorded poses,
  [RECORDING.md](../recording/RECORDING.md#the-recorded-poses)); after the crops it tells
  each size's asked callbacks per camera which poses were cut, none with nobody in the image and None for an image not
  cut, so the inference frame join does not wait for results that do not come. A producer of poses takes its crops from the
  set callbacks (`add_set_callback`), which also give the capture time of each camera cut. An image that is None (its set dropped before) is cut
  from nothing: each size whose turn it is hands its poses on with their crops None, stamped with the image's capture
  time, and the asked callbacks hear them asked, so their results come. Each crop carries the box it was cut at
  (`crop.Image.box`), and the segmentation's mask takes it (`segmentation.Image.box`), where the mask lies in the
  camera image.
- Each model worker waits for the crops' event on its stream and runs there. The pose estimator synchronizes once,
  at the end, to decode its points on the CPU; the segmenter synchronizes once at the end too, so its
  masks are written when handed on, for readers outside the package. The decode stays on the CPU: on the GPU it
  gives the same points but takes longer, its kernel launches costing more than copying the model's outputs
  ([TIMING.md](TIMING.md#the-poses-decode)).

### The model workers

`ModelWorker` is a model on its own thread and stream, a stage of the data pipeline (`utils.Stage`). A worker queues
an item under a key and returns: the newest item per key waits, and one it replaces is counted in the worker's
`settings.dropped` and handed to its `_drop` in its place, as is each item of a run that fails, so what it hands on
stays in capture order and a failed run goes on as missing. A run hands its results on last, once all are made. The pose
estimator and the segmenter keep one key, the batch of players; the detectors one per camera, each
camera's newest image. The thread loads its model on its stream, runs it once at its largest batch so no kernel is
made while running, and then runs every waiting item; items that come meanwhile wait. Each worker keeps its model's
own steps (the pose's ImageNet normalization and SimCC decode, the segmentation's recurrent states) and its callbacks.

A player past a size's `max_players` (the crop step's `dropped_players`) or past the pose model's largest batch
(the pose estimator's `dropped_players`) is counted, warned of at most once a second, and goes on without its crop or
points. With the pose model off (`enabled`) every pose goes on without points. A batch dropped or without crops goes on through the usual callbacks: the pose estimator's poses without points
(NaN, score 0), the segmenter's players with their masks None, the person detector's image as an empty detection, the
face detector's as a frame without faces. A
reader that keeps the latest masks or crops keeps a player's last one over a None, and clears them only when there are
no players, so they do not blank for a frame. The segmenter's players' recurrent states are cleared each
`reset_interval` batches, a failsafe against a state gone wrong. The person detector stretches each image whole into its input, as the device
manip does: nothing is cropped, nobody is lost at the edges, and its boxes map 1:1 onto the frame. It holds the
images until its stream has synchronized, so the upload's memory is not reused while that stream reads it.

The engines run a model's named GPU tensors on the worker's stream. `TrtEngine` gives each worker its own TensorRT
execution context on the worker's thread, which needs no lock between contexts (TensorRT's thread-safety model,
[`engine/trt_runtime.py`](engine/trt_runtime.py)), so the models run side by side. `OnnxEngine` runs ONNX Runtime's CUDA provider on the worker's stream
(`user_compute_stream`), so it waits no more than TensorRT; its outputs come out as torch tensors without a copy
(DLPack). ONNX Runtime plans its kernels per shape, so the ONNX engine pads every batch to the size it was warmed up
at and cuts the outputs back.

| Model               | Worker                 | Input (width x height)  | Precision  | Batch, ONNX / TensorRT |
|---------------------|------------------------|-------------------------|------------|------------------------|
| RTMPose-l           | `PoseEstimator`        | 288x384                 | FP16 (1)   | players, up to 8       |
| RTMPose-m           | `PoseEstimator`        | 192x256                 | FP16       | players, up to 8       |
| RVM MobileNetV3     | `Segmenter`            | 192x256 to 768x1024     | FP16       | players, up to 4       |
| YOLOv8n             | `PersonDetector`       | 480x384 to 640x512      | the file's | one image per camera   |
| SCRFD 10G, 2d106det | `FaceDetector`         | 640x640, 192x192        | the file's | an image, its faces    |

(1) The pose runs FP16 in every app, with its head's two ScaleNorms, its input and its output in FP32: half the time
of FP32, 97% of its points within one SimCC bin of FP32's ([TIMING.md](TIMING.md#the-pose-models)).

### The models and their files

The models' ONNX files sit in `data/models`, in LFS; an engine is built from one on each PC by `scripts/makemodels.bat`,
per app at its batch, as an engine runs only on the TensorRT version and the GPU that built it. TensorRT 11 builds
strongly typed: each layer's precision is its ONNX file's, so an FP16 engine is built from an FP16 ONNX file
(`tools/models/export_rtm_onnx_to_trt.py`). A file's name says `_fp16` when it is FP16 and nothing when it is FP32,
its engine's the same, and the workers log the file they load: the pose's and RVM's (`rvm_mobilenetv3_<size>_fp16`)
are FP16. LFS therefore keeps what an engine is built from and the original it was
made from: each pose model's FP32 original (`rtmpose-l_384x288.onnx`, `rtmpose-m_256x192.onnx`) and the FP16 file the
pose runs (`rtmpose-l_384x288_fp16.onnx`, `rtmpose-m_256x192_fp16.onnx`), made once by
`uv run --with onnxconverter-common python tools/models/convert_onnx_to_fp16.py --fp32-norms --keep-io-types`. Its
library is not one of the project's: it runs only when a model is added. `--fp32-norms` finds each L2 norm by its
structure, as either export writes it (`ReduceL2`, or a square, `ReduceSum` and `Sqrt`), and keeps it FP32: its sum of
squares can overflow FP16's 65504 in other runtimes **(site fact: a LiteRT port of RTMPose)**.

The pose is RTMPose-l trained on Body8, OpenMMLab's own checkpoint (76.7 COCO AP at 256x192, 78.3 at 384x288)
**(seen: its weights against OpenMMLab's file; site fact: the AP)**. `pose_model` (`PoseEstimatorSettings`) picks it or
RTMPose-m trained on Body7 at 192x256, the camera's two models ([OAK4.md](../camera/oak4/OAK4.md#l-and-m)); m is there
to compare. Every app runs l at 288x384: in the app a full room costs 2 to 3 ms more than at 192x256
([TIMING.md](TIMING.md), "The pose's resolution for several players"), for 1.6 AP.

The model is held to these limits **(site fact)**:
- it runs in a fraction of ViTPose's time, which gains as much AP, and decodes without a heatmap
- it is two-stage: the one-stage models (RTMO, YOLO-pose) score below RTMPose-l
- its weights allow commercial use and it runs in the frame's time, which rules out Sapiens
- it reads one frame: the video models need future frames, 33 to 67 ms more latency
- it is the l size: RTMPose-x gains 0.5 AP at 384x288 for nearly twice the file and the time

## The upload

`SerialUploader` is the camera's one hand-off: each frame onto the GPU on its own, the moment it comes, so the
color goes up at once to start the pose and no GPU work and no consumer runs on the camera's thread. `submit_frame` queues the frame and returns: two frames of a kind per
camera wait, and a third drops the oldest, counted (`dropped`). Its own thread makes the corrected camera frame,
which every user of the camera needs:

- the color: `ImageUpload` copies it from a pinned staging buffer (`StagingRing`, `STAGING_COUNT` 3, reused once
  the copy queued from it has run), converts it (BGR, NV12 or mono) to RGB half, straightens it by the tilt's
  reprojection, its map read at a mesh (`map_mesh`), and mirrors it, in one CUDA kernel. From pinned memory the copy is queued and the thread goes on; from
  the frame's own pageable memory it would wait until the GPU had taken it, so only a GPU `STAGING_COUNT` copies
  behind makes it wait. NV12 is read as BT.601 limited range with the chroma repeated, as `getCvFrame` reads an
  OAK4's frame, so the colors match the BGR it replaced; the torch ops repeat the chroma by a broadcast view, as
  `repeat_interleave` waits for the GPU to size its output;
- the depth: copied the same way, through the same ring, its confidence beside it under a key of its own, turned
  into meters and moved onto the color's view at a grid as fine as the depth itself (`aligned_depth_size`), the
  nearest kept where two land on one cell and 0 where nothing lands, straightened and mirrored as the color, handed
  on as a `GpuDepth`: one tensor (H, W, 2), meters and the confidence 0 to 1, the layout GL takes as RG32F. The
  nearest point brings its own confidence: the minimum is taken on its depth's float bits with 255 − the confidence
  in the lowest 8, so of two equally near the surer wins, and the depth keeps 15 bits, under 0.1 mm at 3 m against
  a recording's 3 mm steps. A depth frame without a confidence is a fault: it is dropped, counted in `dropped`, logged
  once and handed on with its depth None.

`CameraSync` groups one moment's frames of several cameras into a set, cut in the middle of the largest gap between
the cameras' phases so a set holds the messages closest together in time, which `BatchUploader.submit_set` puts on the
GPU as one stack (one copy, one round of kernels, when the frames share a size). It stays in this package: it
groups the frames for the upload, the input's first step, and holds nothing of a camera.

The kernels are CUDA C compiled at runtime by the NVRTC torch ships (`preprocessing/cuda_kernels.py`, through ctypes, no extra
package, no CUDA toolkit or compiler). `camera.uploader.depth_kernels` off, or kernels that cannot be compiled or loaded (logged once), run the
same in torch ops, the reference the tests and the harness hold the kernels to; the depth's then run as one CUDA
graph per lens, reprojection and size, with the depth and the confidence its inputs. The torch ops are about a hundred small kernels; launched one by one they held
the uploader 12 ms a frame while the GPU's queue was full, as each launch waits there. `scripts/depth_align_check.py`
holds both to the GL `DepthAlign` shader on recorded frames.

| Depth alignment, P800 recording | GPU a frame         | Pixels off the GL shader by over 1 mm |
|---------------------------------|---------------------|---------------------------------------|
| CUDA kernels (the default)      | 0.07 ms, with copy  | about 1 a frame, at borders           |
| GL `DepthAlign`                 | 0.13 ms             | the reference                         |
| torch ops                       | 0.6 to 1.3 ms       | under 2 a frame, at borders           |

## The inference frame join

`InferenceFrameJoin` is a join: it matches an image and its results of one moment by capture time, as an
`InferenceFrame` (`inference_frame.py`): its identity (`cam_id`, `timestamp`, the image) and its results keyed by
their type (`Depth`, `Poses`, `Masks`, `Crops`), read as `frame[Poses]`, which never raises; a type the frame does
not carry reads as its empty one (no players), as the pose `Frame` reads its features. Each result carries its
camera and its image's capture time; a dropped one holds NaN points, or None for its depth, masks or crops.
A frame holds only items of its own moment: deep_flow joins `Depth`, low_flow `Masks`, hd_trio `Crops`, `Masks` and
`Poses`; a reader that wants the newest poses, as deep_flow's render does, reads them from the board at its tick.

A moment waits, with no timer, for each item it needs: its depth where the app has depth, and each model's result
where the crop step asked the models for the image (`expect`). An item is in when it comes, whatever it holds, and
taken as never coming once a later item of its stream came; a moment whose ask has not come waits for it. A stage
that stopped holds a moment until `KEPT` (8) newer ones wait behind it, the one bound on a wait. The frames go out
in the order of capture. Its submits queue the parts for its own thread (`utils.Stage`), at most 8 of a stream per
camera (the oldest dropped, `dropped` on the panel, and a dropped result matched with NaN or None). The panel shows each
item's latency, from its moment's capture to its arrival (`depth_latency`, `pose_latency`, `mask_latency`,
`crop_latency`).

## Checks

- The package's tests (`tests/` and each model's `tests/`): the queues of the workers with a fake model, the crop
  step, the uploaders, the camera sync and the join, the depth alignment, the detectors on stub and real models.
- `scripts/model_benchmark.py`: an app's models without cameras, the crop models on seeded crops and the detectors on
  one uploaded photo, their times and their outputs against an earlier run, on ONNX or TensorRT.
- `scripts/gpu_input_timing.py` and `scripts/depth_align_check.py`: the upload's kernels against torch ops and GL.
