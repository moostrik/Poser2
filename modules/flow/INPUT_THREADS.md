# The input threads

A frame goes from the camera to the screen through several threads. Each thread does its own work and hands
on; a hand-off returns at once, so no thread waits for another's work, and a frame is dropped only where a
stage cannot keep up, counted, never because a part of it is late. Nothing but the camera runs on a camera's
thread, and no thread waits for the GPU while the GPU has room. deep_flow runs this way; the other apps follow.

"Code" is what the files show; **(deduction)** marks what is inferred from them, **(site fact)** what the
operator saw.

## deep_flow's threads

Per thread, the callbacks in the order they are registered (`apps/deep_flow/main.py`):

| Thread                                            | Runs                                                           | Waits for                                  |
|---------------------------------------------------|----------------------------------------------------------------|--------------------------------------------|
| the camera's (depthai; -sim: the player's reader) | queues each frame for the recorder (live) and the uploader     | nothing                                    |
| the uploader's (`SerialUploader`)                 | uploads each frame and hands it on ([below](#the-uploader))    | the GPU, in a copy while its queue is full |
| the recording join's (`RecordingJoin`)            | matches a capture's items, hands the capture to the recorder   | nothing                                    |
| the tracklets' (depthai)                          | queues them for the uploader, which straightens them           | nothing                                    |
| the poses' (`CameraPoseProducer`)                 | the camera's poses, or the recording's, to the pipeline        | nothing                                    |
| the pipeline's (`PosePipeline raw`)               | RAW, CLEAN, SMOOTH and their users, one capture time waiting   | nothing                                    |
| the frame join's (`PerceptionFrameJoin`)          | joins the image and its depth, hands the frame on              | the next item                              |
| the render                                        | every capture since the last tick, then the fluid              | the GPU, in a copy while its queue is full |

### The uploader

The camera's one hand-off, the `SerialUploader`: each frame onto the GPU on its own, the moment it comes, two
frames of a kind per camera waiting at most (the oldest dropped). Its own thread makes the corrected
camera frame, the color and the depth aligned onto it, as [PERCEPTION.md](../perception/PERCEPTION.md#the-upload)
describes.

The line between the uploader and the flow: what every user of the camera needs (the color's conversion and
straightening, the depth's alignment by the camera's calibration) is the uploader's and reads camera settings
only; what only the flow needs (the view's crop and size, the depth's read into it at its
`tolerance`, the mask) is the flow's view stage ([VIEW.md](VIEW.md)).

When an image is on the GPU, the uploader hands it to the perception frame join, which queues the image for its own
thread and returns. The camera's interval is timed at the camera, by its video stream's meter
([UTILS.md](../utils/UTILS.md#latency-and-the-timing-session)).

The poses do not pass the uploader: the camera, or in a replay the replay camera, hands them to the producer
([PERCEPTION.md](../perception/PERCEPTION.md#the-cameras-poses)), and the producer to the pipeline and the recorder.

### No camera sync

deep_flow poses and tracks every frame on the camera, and has no tracker of its own; `CameraSync` is for the apps
with several cameras.

Every thread in the table that queues, the uploader, the pose producer, the pipeline, the
perception frame join and the recording join, is a `utils.Stage`: its inbox bounded per key or not, a dropped item
counted, warned of and handed on in its place through the usual callbacks (NaN, None, empty)
([UTILS.md](../utils/UTILS.md#stage)).

### The perception frame join

`PerceptionFrameJoin` ([PERCEPTION.md](../perception/PERCEPTION.md#the-perception-frame-join)) joins an image and its depth
of one moment; the render reads the newest poses from the board at its tick.

### The render: every capture

The board keeps each camera's perception frames until the render takes them (`PerceptionFrameStoreMixin.take_perception_frames`, at most
4; beyond that the oldest is dropped and counted). Each tick the render runs every capture since the last, in
order (`_run_perception_frame` in `apps/deep_flow/render/deep_flow_render.py`): its image and depth into GL, the view stage (its color grade
the last of its parts), the motion, and the bridge stepping over the time since the frame before. A tick without a frame runs
none of them, so no stage works on a frame twice; the fluid runs every tick on the tick's `dt`.

With two perception frames in one tick the 3D bridge hands the fluid, per pixel, the density and the temperature of the
frame with the larger amount (`FrameMax`: a density's amount, with its own color, a temperature's size,
with its own warmth), and the newest frame's velocity and z position: a lost frame would show as a gap in the density,
hardly in the velocity. The fluid takes nothing from a bridge that has not stepped yet.

The render takes a CUDA tensor into GL by a copy into a PBO queued on its own stream (`Tensor._update_with_pbo`,
every app). That copy still waits, up to about 4 ms at p95, while the GPU's queue is full; a ring of PBOs filled by
the uploader would move the wait to the uploader, not shrink it.

### Counted

Every drop is counted where it happens, under its stage: the pinned bar's `Drops` shows all stages', and the log names each
([PANEL.md](../panel/PANEL.md#the-pinned-bar)). The perception frame join and the motion show the rate of
the frames they hand on, the average. At start the uploader
drops about ten frames of each kind in the first 0.3 s, while the panel is built **(site fact)**; none after.

## The cadence

The GPU's time per step, the GPU otherwise idle, on a frame of the P800 recording (20261111-123241
([gone](FLOW.md#recordings-gone)), 992 × 800) (`scripts/gpu_input_timing.py`):

| Step                                                              | GPU     | GPU ops |
|-------------------------------------------------------------------|---------|---------|
| color from the recording (BGR): copy, convert, straighten, mirror | 0.57 ms | 8       |
| color from the camera (NV12): the same                            | 0.85 ms | 23      |
| depth: copy and the two kernels                                   | 0.07 ms | 3       |
| a player's crop and the pose model's input                        | 0.11 ms | 6       |

Why nothing waits for the GPU: a thread that waits for it, behind the fluid's GL work and the pose model, hands
its frames on bunched, and the render loses those that land in one tick with the next. Live, P800 at 50 fps,
NEURAL_480, USB, 45 s each, the camera's thread converting on the GPU itself:

| Stream                             | Waiting on the GPU      | Not waiting               |
|------------------------------------|-------------------------|---------------------------|
| the camera's thread per frame      | mean 5.6, p95 16 ms     | mean 1.6, p95 2.6 ms      |
| captures arriving, p95 / max       | 34.6 / 92 ms            | 22.2 / 30.5 ms            |
| captures the motion measures       | 1816 of 2202 (82%)      | 2235 of 2249 (99.4%)      |
| the dye still for over 50 ms       | 197 times, up to 104 ms | 0, at most 45.6 ms        |
| render ticks                       | 80/s                    | 118/s                     |

Checked without the app: the uploader's queue and its depth (`test_uploader`), the perception frame join (`test_perception_frame_join`),
the crops cut without `synchronize` (`test_crop_step`), the alignment's two paths on known geometry
(`test_depth_align`), the view's geometry and the depth's read (`test_view_window`), the board's captures
(`test_perception_frames`); in GL, by the scripts above.
