# Perception

The camera frames on the GPU and the models that run on them. An app's cameras hand their frames to an uploader,
which puts them on the GPU once; the crop step cuts each player's box from those images, and the models run
on the crops or the whole images, each on its own thread and CUDA stream. The upload and the models are one package:
every app uses them together, and the crop step and the detectors read the upload's images. What is not built is in
[PERCEPTION_PLAN.md](PERCEPTION_PLAN.md), the models' times in [TIMING.md](TIMING.md); how the threads of an app hand
on is in [INPUT_THREADS.md](../flow/INPUT_THREADS.md). **(deduction)** marks what is inferred.

No code in the package is one app's: the face model is smile's alone, the segmentation hd_trio's and low_flow's,
`CameraPoseProducer` deep_flow's and low_flow's, but each is general code with one user, as the camera's backends are.

## Its models and settings

- Perception owns the PC's models, as the camera owns what runs on it
  ([CAMERA.md](../camera/CAMERA.md#the-camera-beside-perception)); neither defines the other's.
- The PC's pipeline has its settings classes here, the camera's in the camera package. No settings object goes from one
  pipeline to the other: an app with one pipeline shows only its groups, and low_flow, which holds both, shows both.
  Where both run the same rule, each holds its own copy, and the parity guards (`tests/test_parity.py`) keep them equal.
- Which components, stages and models an app has is chosen in its code (its composition root) and passed through
  constructors; a component's own values, live or `Field.INIT`, are its settings. An app shows a structure choice only
  on purpose, as one setting (low_flow's `device`).
- Each component has one settings class and one panel group, in pipeline order; the runner is a component of its own,
  by composition, and its settings are a group inside its model's (`settings.runner`).

## The parts

`upload/` puts the cameras' frames on the GPU (the uploaders, depth alignment, camera sync, tracklet straightening);
`runner/` holds what the models share; each model has its package; the perception stage, the crop step, the perception
frame and its join sit at the root.

| Part                                 | File                                                | Its thread     | Does                                                               |
|--------------------------------------|-----------------------------------------------------|----------------|--------------------------------------------------------------------|
| `SerialUploader`                     | `upload/serial_uploader.py`                         | its own        | each frame of one camera onto the GPU, the moment it comes         |
| `CameraSync`, `BatchUploader`        | `upload/camera_sync.py`, `batch_uploader.py`        | its own, each  | several cameras' frames of one moment, as one set, onto the GPU    |
| `TrackletStraightening`              | `upload/tracklet_straightening.py`                  | its reader's   | tracklets straightened as their frame                              |
| `ImageUpload`                        | `upload/image_upload.py`                            | the uploader's | the GPU work both uploaders share                                  |
| `DepthAligner`                       | `upload/depth_align.py`, `cuda_kernels.py`          | the uploader's | the depth moved onto the color's view                              |
| `PlayerSelector`                     | `player_selector.py`, `player_selection.py`         | its own        | each camera's players, chosen from its tracklets                   |
| `Perception`                         | `perception.py`                                     | its own        | each image set and the players: a frame each, their boxes, the crops |
| `BoxPredictor`                       | `box_predictor.py`                                  | perception's   | each player's box at the image's capture time, and its age         |
| `CropStep`                           | `crop_step.py`, `crop.py`                           | perception's   | every player's box cut at every size, in one pass                  |
| `PoseDetector`                       | `pose/`                                             | its own        | RTMPose, 17 points a player                                        |
| `CameraPoseProducer`                 | `pose/camera_pose_producer.py`                      | its own        | the poses a camera makes, live or recorded, as pose sets           |
| `PersonSegmenter`                    | `segmentation/`                                     | its own        | Robust Video Matting, a mask a player                              |
| `SegmentationMasksTrackCodec`        | `segmentation/segmentation_masks_track_codec.py`    | the recorder's | its masks as a recording's tracks, and back on the GPU             |
| `PersonDetector`                     | `person/`                                           | its own        | the camera's YOLO, the players' boxes on the PC (the PC detector, perception's last model) |
| `FaceDetector`                       | `face/`                                             | its own        | SCRFD and the 106 landmarks, the faces (smile)                     |
| `Runner`, `ScheduledRunner`          | `runner/runner.py`                                  | its stage's    | runs a model on its own thread and stream, a `utils.Stage`         |
| `Engine` (`OnnxEngine`, `TrtEngine`) | `runner/`                                           | the runner's   | a model file run on GPU tensors, ONNX Runtime or TensorRT          |
| `PoseDetectorModel` and the others   | `models.py`                                         |                | the PC's models, each with its card: files, input, box layout      |
| `PerceptionFrameJoin`                | `perception_frame_join.py`, `perception_frame.py`   | its own        | an image and the results of one moment, as a `PerceptionFrame`     |
| `PerceptionHealth`                   | `perception_health.py`                              | the render's   | perception's streams as one pinned light                           |

## The perception stage

`Perception` (`perception.py`) is the data pipeline's perception stage, and the pose pipeline's frame source: the poses
come out of it, whoever makes them, and with their set's capture times by camera (`add_pose_set_callback`), so
an empty set names its images too. What makes the poses with points is a producer
(`PoseProducer`), which every app makes the pose model, of the crop step's poses, and whose `submit` it adds to the crop
step's set callbacks; the camera's poses need no perception stage ([the camera's poses](#the-cameras-poses)). The player selector's (or the panoramic tracker's) callback latches each slot's newest tracklet (`set_tracklets`); an
uploaded image set (`submit`, the uploader's snapshot callback) is queued for its own thread (`utils.Stage`), which
makes a `Frame` per slot whose camera is in the set, and hands the frames and the set to the crop step. At most `WAITING` sets wait; beyond that
the oldest is dropped, counted, and goes on in its place with every image None, so the models hand on
their results (NaN points, masks and crops None) in capture order.

- Its slots are `max_players`, keyed by the players' `track_id`; a key at or above it produces no pose and is
  logged. The player selector's apps hold `max_players` = its players per camera × `num_cams`.
- Only the stage that chooses the players ends a player: a slot goes on as long as it hands it on. A player the detector dropped keeps
  being cropped at their last box, so a missed detection neither interrupts their pose nor resets the filters
  downstream. Without a box predictor (low_flow) that lasts until the player selector ends them, its `stay.timeout`
  the one timeout, as on the camera. A `BoxPredictor` (white_space, hd_trio) judges a box's age here too: past its
  `max_age` their box is NaN, so they are cut from nothing and go on with NaN points until then. The age is the
  consumer's to judge: a tracker's status can stay TRACKED on a stale box (a camera that stops sending), and the
  panoramic tracker filters nothing on freshness. It is not set below a few frames: a fresh
  detection is already some milliseconds old when its image is cropped, so at 0 nobody would be posed.
- A player the tracker has lost keeps being posed: the pose crop is cut around all the points of their last pose
  (`pose_box`), or at the tracker's frozen box where there is none, plus the padding, as on the camera
  ([OAK4.md](../camera/oak4/OAK4.md#pose-stages)). The stage tells the crop step who is lost and since when they are a
  player; the producer hands its poses back to it (`set_last_poses`). In low_flow; the segmentation's crop stays at the tracker's box.
- The tracker's boxes come late: a box is measured on an earlier image than the one it is cut from. An app whose
  detector falls behind its images takes a `BoxPredictor` (`box_predictor.py`; hd_trio, white_space). `enabled`,
  each player's box is predicted to the image's capture time by a Kalman filter on the tracker's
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
- With the PC detector (a `PersonDetector` given; low_flow builds it on `device` `PC`, live and in playback, and no
  model is loaded without it), the detector is the last model: after the
  crops, each image of a set that is due goes to it (a None image of a dropped set to none), on the same upload and in submission order
  behind the crop models. A set is due every `interval`-th time, shifted by `offset` (`ScheduledRunner.is_due`), by the stage's one count of its
  sets, dropped ones included, which the crop step reads too. A set that is not due sends the detector and the tracker
  nothing: no miss, and the track's `age`, which counts its matches, stands still. The two can alternate
  (the detector's `interval` 2 and `offset` 1, the pose's `interval` 2): the pose runs on one frame and the detector on the next,
  and a pose's box is that of the frame before it, as when the detector runs on every frame. A recording made so holds
  tracklets on every other frame and poses on the ones between. The detector's boxes serve the images after this one, through the OC-SORT tracker
  ([TRACKER.md](../tracker/TRACKER.md#the-oc-sort-tracker)) and the player selector, so no image waits for detection; they
  come late as a camera's do. Its input size is its model's, which the app passes it (`PersonDetectorModel`). It takes
  the uploaded images (`GpuImage`), so a frame goes to the GPU once: both runtimes stretch it into the model there and
  hand back only the box and person rows. The images are straightened, so its boxes need no `corrected_roi`, where the
  camera's detector looks at the frame before the correction. Its times are in
  [TIMING.md](TIMING.md#the-pc-person-detector-at-p1080). Whether ONNX
  Runtime and TensorRT honour a CUDA stream priority, which could put the crop models before it on the GPU as well,
  is not checked.

## The player selector

`PlayerSelector` (`player_selector.py`) chooses the players from a camera's tracklets: it tracks nothing itself, the
OC-SORT tracker or the camera's does ([TRACKER.md](../tracker/TRACKER.md)). It runs on its own thread, as the host
trackers do: a camera's message is queued (`submit_cam_tracklets`), and the tracklet bang (`update`) wakes it for a tick
at the time of the message that triggered it, which emits a `TrackletDict` keyed by player slot.

It holds up to `max_players` players per camera, each on a slot of its own: the slots of a camera follow those of the
camera before, so with one player a slot is its camera's id. The app passes `num_cams` and `max_players`. Which tracks
are the players is the selection's, plain functions without state (`select_players` in `player_selection.py`). Each
camera message is handled whole, slot by slot, then expires the camera's players at the message's time, and goes on at
once (`add_cam_tracklets_callback`) as a camera that selects its players hands it on: its tracklets named with their
player's slot (`track_id`, None for nobody's) and the camera's players, a REMOVED one once. hd_trio records it as the
camera's truth. A message without tracks is handled too, so a camera that sees nobody expires its player; a camera
that sends no messages keeps it **(deduction)**:

| the message                                        | result                                               |
|----------------------------------------------------|------------------------------------------------------|
| holds the slot's player, REMOVED                   | the player is removed after this tick                |
| holds the player, LOST or outside the stay area    | the player goes LOST, box and `last_active` kept     |
| holds the player                                   | the player's box is refreshed, `created_at` kept     |
| the slot was free, a track is in the enter area    | the oldest such track (`device_age`) takes the slot  |

The enter area is `enter.center`, `enter.height` and `enter.bottom`, with `enter.delay`, timed by stamps: a track enters
that long after the frame it first appeared in (`first_stamps`, gone once a message says it REMOVED or holds it no
more), so a skipped detector run does not shift it. The stay area is the looser `stay.center` and `stay.height`, so a
player moving off center or crouching stays. Of two tracks equally old the one nearest the area's center is first,
then the lowest device id. A player not detected for `stay.timeout` is removed, which in deep_flow and low_flow also
ends their pose, as perception has no timeout of its own there. Its range ends at `LOST_TIME` (`modules.tracker`), as
the device's or the OC-SORT tracker's REMOVED ends a player whatever it says. A person past `max_players` is ignored
until a slot is free.

Where the OAK4 selects its players, before its crops ([OAK4.md](../camera/oak4/OAK4.md#pose-pipelines)), the PC runs
no selector: the camera hands on its players itself. That is deep_flow, and low_flow on `device` `CAMERA`; their
replays hand on the recorded players ([RECORDING.md](../recording/RECORDING.md#the-replay-camera)). hd_trio and
low_flow on `PC` run this selector. The camera's selection (`oak4/stages/player_selection.py`) follows this one's rule,
as its own copy: the camera imports no perception, and `tests/test_parity.py` holds the two copies' sources equal.

## The camera's poses

An OAK4 that runs a pose pipeline, live or fed, poses its players itself and hands each frame's poses over complete: per player
the slot, the points and the box of the crop they were found in (`CameraPoses`), one message a frame, empty with nobody in it, in
the straight image. `CameraPoseProducer` (`pose/camera_pose_producer.py`) makes pose frames of a message, each with the
crop's box and its points normalized to it, and hands them on as a set with the capture time, on its own thread. It
matches nothing. A box is at the pose model's aspect, as the camera cuts it; the angles count on it.

- The camera hands on a frame whose poses were lost itself, ahead of the next poses, at that frame's capture: the last players, without
  box and points ([OAK4.md](../camera/oak4/OAK4.md#pose-stages)). Only the camera's player selection ends a player, so it is not empty.
- In a replay the poses' replay hands over the recording's poses as the same message
  ([RECORDING.md](../recording/RECORDING.md#the-recorded-poses-and-masks)), and the rest is the same code.
- After a lost id the player keeps the points of the crop around their last pose, up to the player selector's
  `stay.timeout`, as it holds the player on the lost id and takes no new one until then.
- The poses need neither the image nor the perception stage: neither flow app builds one with the camera's poses, the
  producer is the pose pipeline's frame source (`track_ids`, `add_frames_callback`).
- A set is one camera's. The pose pipeline resets a player not in a set (`FilterTracker`), so several cameras that pose
  their players need their messages brought together as one set first, as `CameraSync` does the frames. No app has them.
- When the poses stop while the frames go on, nothing is handed on, and the last pose stays.
- deep_flow takes its poses no other way, against "Prefer a PC stage for every stage a camera runs on its device" on
  purpose; it has no model on the PC. low_flow takes them with `device` `CAMERA`, to compare with the PC's model.

low_flow's `device` chooses where its perception runs, the camera's poses or the PC's model: its two routes are in
[LOW_FLOW.md](../../apps/low_flow/LOW_FLOW.md#the-perception-routes).

## The camera's masks

All perception on the camera lets low_flow run on a simpler PC **(site fact)**; its `PC` route keeps the PC detector and
RVM as the testing ground for hd_trio's PC pipeline, and deep_flow, which needs no mask, runs YOLO26n without its mask
head, whose boxes come 2 to 4 ms sooner than YOLO26n-seg's and whose poses no later than YOLOv8n's
([TIMING.md](TIMING.md#a-faster-people-finder-on-the-camera-the-probe)).

With the camera's poses, live or fed, low_flow's masks are the camera's too: its YOLO26n-seg finds each frame's mask,
each pixel the slot of the player it shows, at the detector's 640x512 ([OAK4.md](../camera/oak4/OAK4.md#pose-stages)),
and RVM is not loaded. A recording holds them, and a replay plays them
([RECORDING.md](../recording/RECORDING.md#the-recorded-poses-and-masks)); hd_trio records RVM's masks, and a replay
plays them in RVM's place. The camera's mask is coarse, its edge 4 px off
RVM's in the crop on average, and moves more from frame to frame ([TIMING.md](TIMING.md#lowflows-mask-from-the-camera-the-probe)).

Perception hands the camera's masks on as they came, unfiltered: each frame's mask of slots is a result of its own
(`FrameMasks`, beside RVM's `Masks`), which the perception frame join pairs with its image by capture time. One comes
for every image the camera's detector ran on, so the join waits for it as for the depth; it comes later than the image, after the detector, the suppression and the tracker on the camera, and an image the
detector skipped goes out without one once a later mask came. No crop is cut for it: the crop step cuts nothing on this
route. The render refines it where it holds the frame: low_flow's view cuts the player's mask at its window and moves
its edge onto the view's image with the GL guided filter deep_flow's view uses (`ViewMask` in
`apps/low_flow/render/layers/view/view_mask.py`). A player the camera's mask does not hold (lost to the tracker, or not
picked) has no mask.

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
  camera's image, their capture times, the event (`upload/source.py`). Then, for the readers outside the
  package, it waits for its stream and hands the images and the depth on written (`add_finished_gpu_image_callback`,
  `add_finished_gpu_depth_callback`), only when such a callback is registered. The readers in the package are queued
  before that wait, so none of them waits for it. A wait that fails is logged: the finished image callbacks get nothing
  of it, the finished depth callbacks the depth as dropped (`GpuDepth` without its depth).
- The crop step takes the frames with the snapshot they are for, from the perception stage, and cuts from exactly
  those images at each size it was made with (the pose model's, and where a segmentation runs, its own), from one box
  per player. The segmentation's size is the cameras' delivered rows at 3:4 (`segmentation.crop_size`), which the app
  passes the segmenter and the crop step: the largest player is cut at the camera's own resolution, never upscaled,
  and one size for every player keeps a frame's crops one batch. A size's padding is its model's setting (`padding` in `PoseDetectorSettings`, `PersonSegmenterSettings`), one value for both axes: the crop is grown to the output's aspect, which
  recomputes one axis from the other, so only one padding counts, the height for a narrow (standing) box, the width
  for a wide one (arms out, crouching); RTMPose was trained on boxes padded by 0.25, scale-jittered around that. A
  crop larger than the output is scaled down antialiased: plain bilinear would sample only a 2x2 neighborhood of each
  output pixel and alias. All sizes share one `crops_ready` event; each size has its own callbacks, and its finished callbacks
  for readers outside the package, called after the crop stream has run. It cuts the perception stage's
  box, so it runs on that stage's thread, not in the upload. A size is cut
  for the sets of its model's turn, by the perception stage's count. Its set callbacks (`add_set_callback`, and
  `add_finished_set_callback` with the crops written) hear every set with the capture time of each camera in it: the
  poses cut, none with nobody in the image, or None off the model's turn. The models take every set through their
  runner and answer each camera in capture order, None where they did not run (off its turn), so every image gets one
  result of each model; the segmenter off answers none, as it has no masks to hold, which keeps "not searched" apart from "nobody", as the
  recording's `null` and `{}` do. An image that is None (its set dropped before) is cut
  from nothing: each size whose turn it is hands its poses on with their crops None, stamped with the image's capture
  time, and its results come NaN and None. Each crop carries the box it was cut at
  (`crop.Image.box`), and the segmentation's mask takes it (`segmentation.Image.box`), where the mask lies in the
  camera image.
- Each model waits for the crops' event on its stream and runs there. The pose detector synchronizes once,
  at the end, to decode its points on the CPU; the segmenter synchronizes once at the end too, so its
  masks are written when handed on, for readers outside the package. The decode stays on the CPU: on the GPU it
  gives the same points but takes longer, its kernel launches costing more than copying the model's outputs
  ([TIMING.md](TIMING.md#the-poses-decode)).

### The runners

The models of the perception stage take turns: each has its `interval`, the frames from one run to the next, and its
`offset` (`ScheduledRunnerSettings`, the `runner` group inside its model's settings), on the PC only, for a model that cannot keep up with the cameras; the camera poses every
frame. The stage counts its sets, and asks the detector, as the crop step asks each crop's model, whether a set is its turn
(`ScheduledRunner.is_due`).

A model class holds its model's steps; its runner (`Runner`, by composition) runs them on its own thread and stream, a
stage of the data pipeline (`utils.Stage`). A runner queues
an item under a key and returns: the newest item per key waits, and one it replaces is counted
and handed to the model's `drop` in its place, as is each item of a run that fails, so what it hands on
stays in capture order and a failed run goes on as missing. A run hands its results on last, once all are made. The pose
detector and the segmenter keep one key, the batch of players; the person and face detectors one per camera, each
camera's newest image. The thread loads its model on its stream, runs it once at its largest batch so no kernel is
made while running (the model's `setup`), and then runs every waiting item (`process`); items that come meanwhile
wait. `start` returns at once, so the models load side by side and beside the cameras; an app calls each model's
`wait_ready` last in its start, which raises when the model cannot load (its file missing, its engine refused), and
the launcher then stops the app and exits with code 1. Each model class keeps its model's
own steps (the pose's ImageNet normalization and SimCC decode, the segmentation's recurrent states) and its callbacks.

A player past the crop step's `max_players` or past a crop's model's largest batch is left out by the crop step:
counted for each crop, warned of at most once a second, and on without its crop, so no crop is cut that its model would
not run; the models hand it on without results. A batch dropped or without crops goes on through the usual callbacks: the pose detector's poses without points
(NaN, score 0), the segmenter's players with their masks None, the person detector's image as an empty detection, the
face detector's as a frame without faces. The face detector's landmarks run an image's best-scored faces up to their
largest batch; the rest go on with their landmarks and eyes NaN, counted. A
reader that keeps the latest masks or crops keeps a player's last one over a None, and clears them only when there are
no players, so they do not blank for a frame. The segmenter keeps each player's recurrent state with the
player's birth, which the crop carries (its tracklet's `created_at`): a new player on the id starts from zero, a player
whose image dropped keeps it, and an id no longer among the poses lets it go. With `reset_enabled` every state is also
cleared each `reset_interval` batches, a failsafe against a state gone wrong. The person detector stretches each image whole into its input, as the device
manip does: nothing is cropped, nobody is lost at the edges, and its boxes map 1:1 onto the frame. Like every
model, it marks each image it reads on its stream (`record_stream`), so the upload's memory is not reused while that
stream reads it.

The engines run a model's named GPU tensors on the runner's stream. `TrtEngine` gives each model its own TensorRT
execution context on the runner's thread, which needs no lock between contexts (TensorRT's thread-safety model,
[`runner/trt_engine.py`](runner/trt_engine.py)), so the models run side by side. `OnnxEngine` runs ONNX Runtime's CUDA provider on the runner's stream
(`user_compute_stream`), so it waits no more than TensorRT; its outputs come out as torch tensors without a copy
(DLPack). ONNX Runtime plans its kernels per shape, so the ONNX engine pads every batch to the size it was warmed up
at and cuts the outputs back. Each model hands its engine its largest batch (`max_batch`); a TensorRT engine whose
batch range lacks it is refused at load, and a batch outside its range at run, each naming the engine file, so an
engine built for another app's batch is found at start.

| Model               | Worker                 | Input (width x height)  | Precision  | Batch, ONNX / TensorRT |
|---------------------|------------------------|-------------------------|------------|------------------------|
| RTMPose-l           | `PoseDetector`         | 288x384                 | FP16 (1)   | players, up to 8       |
| RTMPose-m           | `PoseDetector`         | 192x256                 | FP16       | players, up to 8       |
| RVM MobileNetV3     | `PersonSegmenter`      | the crop's (2)          | FP16       | players, up to 4       |
| YOLOv8n             | `PersonDetector`       | 512x448 (3)             | the file's | one image per camera   |
| YOLO26n             | `PersonDetector`       | 640x512 (3)             | the file's | one image per camera   |
| YOLO26n-seg         | `PersonDetector`       | 640x512 (3)             | the file's | one image per camera   |
| SCRFD 10G, 2d106det | `FaceDetector`         | 640x640, 192x192        | the file's | an image, its faces    |

(1) The pose runs FP16 in every app, with its head's two ScaleNorms, its input and its output in FP32: half the time
of FP32, 97% of its points within one SimCC bin of FP32's ([TIMING.md](TIMING.md#the-pose-models)).
(2) RVM takes the crop at its size and gives the matte at it: its graph resizes the crop to the network's 480x640,
the largest RVM gives for full-body shots **(site fact: its README)**, and its refiner (a deep guided filter) brings the
matte back to the crop's size, guided by the full crop. Only the matte is an output; the segmenter makes the foreground
from it. The engine's one optimization profile spans crops from 384x512 to 1080x1440
([TIMING.md](TIMING.md#the-mask-at-the-crops-size)).
(3) The PC detector runs the camera's model, so the PC's tracker sees the boxes the camera's would: YOLOv8n at the
OAK-D's size (no app runs it: white_space finds its players on the OAK-D), YOLO26n at the OAK4's (low_flow, and hd_trio on its three cameras in one batch), the app's pick in code. YOLO26n is
exported with the camera's one-to-one head (`tools/models/export_yolo_to_onnx.py`), its boxes as corners, and
each model's card (`models.py`) gives its box layout; the suppression runs on both. YOLO26n-seg, the camera's mask
model, is exported with that head, its candidates' mask coefficients and its prototypes; its card says `masks`, and the
detector makes each image's mask on the GPU as the camera's parser does (`person/mask.py`: the logits brought up to the
input's size, cut at each kept box, above one half, the higher score's where they overlap) and hands it on with its
boxes (`Detection.mask`, each pixel its box's index). No app runs it yet; its masks match the camera's at a mean IoU of
0.92 ([TIMING.md](TIMING.md#yolo26n-seg-on-the-pc)).

### The models and their files

The models' ONNX files sit in `data/models`, in LFS; an engine is built from one on each PC by `scripts/makemodels.bat`,
per app at its batch, as an engine runs only on the TensorRT version and the GPU that built it. TensorRT 11 builds
strongly typed: each layer's precision is its ONNX file's, so an FP16 engine is built from an FP16 ONNX file
(`tools/models/export_rtm_onnx_to_trt.py`). A file's name says `_fp16` when it is FP16 and nothing when it is FP32,
its engine's the same, and the models log the file they load: the pose's and RVM's (`rvm_mobilenetv3_640x480_fp16`,
named after its network's size) are FP16, and so are low_flow's detectors at 640x512 (`yolo26n_coco_640x512_fp16`, `yolo26n_seg_coco_640x512_fp16`, made by onnxruntime's converter, `tools/models/export_yolo_onnx_to_trt.py`). RVM's is exported by `tools/models/export_rvm_to_onnx.py`, which needs
torchvision, not one of the venvs' libraries: it runs only when the model is exported again. LFS therefore keeps what an engine is built from and the original it was
made from: each pose model's FP32 original (`rtmpose-l_384x288.onnx`, `rtmpose-m_256x192.onnx`) and the FP16 file the
pose runs (`rtmpose-l_384x288_fp16.onnx`, `rtmpose-m_256x192_fp16.onnx`), made once by
`uv run --with onnxconverter-common python tools/models/convert_onnx_to_fp16.py --fp32-norms --keep-io-types`. Its
library is not one of the project's: it runs only when a model is added. `--fp32-norms` finds each L2 norm by its
structure, as either export writes it (`ReduceL2`, or a square, `ReduceSum` and `Sqrt`), and keeps it FP32: its sum of
squares can overflow FP16's 65504 in other runtimes **(site fact: a LiteRT port of RTMPose)**.

The pose is RTMPose-l trained on Body8, OpenMMLab's own checkpoint (76.7 COCO AP at 256x192, 78.3 at 384x288)
**(seen: its weights against OpenMMLab's file; site fact: the AP)**. The app picks it in code (`PoseDetectorModel`), or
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
camera wait, and a third drops the oldest, counted. Its own thread makes the corrected camera frame,
which every user of the camera needs:

- the color: `ImageUpload` copies it from a pinned staging buffer (`StagingPool`, `STAGING_COUNT` 3, reused once
  the copy queued from it has run), converts it (BGR, NV12 or mono) to RGB half, straightens it by the tilt's
  reprojection, its map read at a mesh (`map_mesh`), and mirrors it, in one CUDA kernel. From pinned memory the copy is queued and the thread goes on; from
  the frame's own pageable memory it would wait until the GPU had taken it, so only a GPU `STAGING_COUNT` copies
  behind makes it wait. NV12 is read as BT.601 limited range with the chroma repeated, as `getCvFrame` reads an
  OAK4's frame, so the colors match the BGR it replaced; the torch ops repeat the chroma by a broadcast view, as
  `repeat_interleave` waits for the GPU to size its output;
- the depth: copied the same way, through the same pool, its confidence beside it under a key of its own, turned
  into meters and moved onto the color's view at a grid as fine as the depth itself (`aligned_depth_size`), the
  nearest kept where two land on one cell and 0 where nothing lands, straightened and mirrored as the color, handed
  on as a `GpuDepth`: one tensor (H, W, 2), meters and the confidence 0 to 1, the layout GL takes as RG32F. The
  nearest point brings its own confidence: the minimum is taken on its depth's float bits with 255 − the confidence
  in the lowest 8, so of two equally near the surer wins, and the depth keeps 15 bits, under 0.1 mm at 3 m against
  a recording's 3 mm steps. A depth frame without a confidence is a fault: it is dropped, counted, logged
  once and handed on with its depth None.

`CameraSync` groups one moment's frames of several cameras into a set, cut in the middle of the largest gap between
the cameras' phases so a set holds the messages closest together in time, which `BatchUploader.submit_set` puts on the
GPU as one stack (one copy, one round of kernels, when the frames share a size). It stays in this package: it
groups the frames for the upload, the input's first step, and holds nothing of a camera.

The kernels are CUDA C compiled at runtime by the NVRTC torch ships (`upload/cuda_kernels.py`, through ctypes, no extra
package, no CUDA toolkit or compiler). The uploader always takes them; kernels that cannot be compiled or loaded (logged once) run the
same in torch ops, the reference the tests and the harness hold the kernels to; the depth's then run as one CUDA
graph per lens, reprojection and size, with the depth and the confidence its inputs. The torch ops are about a hundred small kernels; launched one by one they held
the uploader 12 ms a frame while the GPU's queue was full, as each launch waits there. `scripts/depth_align_check.py`
holds both to the GL `DepthAlign` shader on recorded frames.

| Depth alignment, P800 recording | GPU a frame         | Pixels off the GL shader by over 1 mm |
|---------------------------------|---------------------|---------------------------------------|
| CUDA kernels (the uploader's)  | 0.07 ms, with copy  | about 1 a frame, at borders           |
| GL `DepthAlign`                 | 0.13 ms             | the reference                         |
| torch ops                       | 0.6 to 1.3 ms       | under 2 a frame, at borders           |

## The perception frame join

`PerceptionFrameJoin` is a join: it matches an image and its results of one moment by capture time, as a
`PerceptionFrame` (`perception_frame.py`): its identity (`cam_id`, `timestamp`, the image) and its results keyed by
their type (`Depth`, `Poses`, `Masks`, `Crops`), read as `frame[Poses]`, which never raises; a type the frame does
not carry reads as its empty one (no players), as the pose `Frame` reads its features. Each result carries its
camera and its image's capture time; a model's holds None where it did not run on the image and none with nobody in
it; a dropped one holds NaN points, or None for its depth or a player's mask or crop.
A frame holds only items of its own moment: deep_flow joins `Depth`, low_flow `Masks`, hd_trio `Crops`, `Masks` and
`Poses`; a reader that wants the newest poses, as deep_flow's render does, reads them from the board at its tick.

A moment waits, with no timer, for a result of each type the app joins, as one comes for every image. An item is in
when it comes, whatever it holds, and taken as never coming once a later item of its stream came. A stage that
stopped holds a moment until `KEPT` (8) newer ones wait behind it, the one bound on a wait. The frames go out
in the order of capture. Its submits queue the parts for its own thread (`utils.Stage`), at most 8 of a stream per
camera (the oldest dropped, and a dropped result matched with NaN or None).

## Perception's health

Each producer meters its own stream, since only it knows the rate the stream should have: a `StreamMeter` per camera
and a `StreamSettings` group in its own settings ([stream_meter.py](../camera/stream_meter.py)), the worst camera's
shown, written by its `update` on the app's tick. A model takes the cameras' rate by constructor and is gray without
one, as in the scripts. It counts where it ran, a set without players included, and never in its drop path: a dropped
item goes on as an empty result, and counted there it would hide a model that falls behind. The drops themselves are
counted in the one "drops" tally.

| Producer              | Stream              | Judged against                        | Apps                              |
|-----------------------|---------------------|---------------------------------------|-----------------------------------|
| `PersonDetector`      | `detections`        | the cameras' rate ÷ `runner.interval` | hd_trio, low_flow PC              |
| `PoseDetector`        | `poses`             | the cameras' rate ÷ `runner.interval` | hd_trio, low_flow PC, white_space |
| `PersonSegmenter`     | `masks`             | the same; gray while off              | hd_trio, low_flow PC              |
| `FaceDetector`        | `faces`             | the rate of the images handed to it   | smile                             |
| `PerceptionFrameJoin` | `perception_frames` | the cameras' rate                     | hd_trio, low_flow, deep_flow      |

The player selector runs no model and has no meter. On the camera route the camera runs every model on every image,
and the app's `CameraPerception` meters what it takes onto the PC against the cameras' rate.

`PerceptionHealth` pins one light, "perception", in every app, beside the camera's (smile has none, so beside
"drops"): a `HealthLight` ([UTILS.md](../utils/UTILS.md#health-light)) whose parts are each camera's meter of each
stream, named after its camera, each verdict read from the meter. It is updated on the render tick after the
readouts. Drops are not counted in it: every stage adds its drops to the one tally behind the "drops" light.

## Checks

- The package's tests (`tests/` and each model's `tests/`): the runners' queues with a fake model, the crop
  step, the uploaders, the camera sync and the join, the depth alignment, the detectors on stub and real models.
- `scripts/model_benchmark.py`: an app's models without cameras, the crop models on seeded crops and the detectors on
  one uploaded photo, their times and their outputs against an earlier run, on ONNX or TensorRT.
- `scripts/gpu_input_timing.py` and `scripts/depth_align_check.py`: the upload's kernels against torch ops and GL.
- The parity guards: the camera's pipeline and the PC's each run their own copy of the player selection, the player's end, the
  crop and the lost player's crop box. `tests/test_parity.py` runs the same players and boxes through both, the
  camera's from its crop Script's source, and holds their default values equal. `scripts/perception_parity.py` feeds a
  recording to the OAK4 and through the PC's stages and reports how far apart the device-only stages are: the
  detector, the tracker, the pose model and the masks ([TIMING.md](TIMING.md#the-camera-pipeline-against-the-pcs));
  run it when either side's model or values change.
