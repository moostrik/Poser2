# OAK4

For whoever sets up, tunes or changes the OAK4 camera path. This document says what the camera delivers, at what latency, and why it is configured this way. Deep Flow is the app it was measured for. The backend's structure is in the docstrings of [camera.py](camera.py) and [pipeline.py](pipeline.py).

Every number assumes this configuration unless its table says otherwise:

| Item     | Value                                                   |
|----------|---------------------------------------------------------|
| Camera   | OAK-4-PRO-W, serial 2856515419, RVC4                    |
| Sensors  | IMX586 color on CAM_A, OV9282 stereo on CAM_B and CAM_C |
| Software | OS 1.45.0, depthai 3.11; runs OS 1.49.1, depthai 3.12.2 |
| Link     | USB, reading 5 Gbps                                     |
| Frame    | `P720`, 60 fps, 896x720 NV12, undistorted               |
| Boxes    | model chain `PERSONS`: yolo26n, 640x512                 |
| Depth    | `DepthModel` `NEURAL_480`, 480x300, aligned on the GPU  |
| PC       | i7-13700K with UHD 770, RTX 4090                        |

## Operating

### First setup

1. Build the venv with `scripts\install.bat deep_flow` (or `low_flow`; see the [README](../../../README.md)). The model archives come with git LFS: the person detectors, YOLO26n and YOLO26n-seg, compiled in Luxonis's modelconverter image ([TIMING.md](../../perception/TIMING.md#boxes-and-masks-on-the-oak4), [the probe](../../perception/TIMING.md#a-faster-people-finder-on-the-camera-the-probe)), and the pose chains' pose models, compiled by [oak4_compile.py](../../../scripts/oak4_compile.py) ([models.py](models.py), `CHAINS`).
2. Update the camera to Luxonis OS 1.49.1 with `oakctl device update -d usb:<location> -y`, after `oakctl self-update --skip-usbd` in an Administrator terminal (the USB internet sharing service is not needed). depthai 3.12 fixes a new session taken before the old one has exited only from OS 1.47.0, and on 1.25.3 depthai could not start a session over USB. The `--info` form of the update command needs `-y`, or it waits on a prompt. From 1.47.0 a camera that used a fallback MAC gets a new one, so its Ethernet address can change.
3. Connect USB. A camera on USB and Ethernet at once is listed twice under one id, so `link` picks the route; when that route is missing, the camera opens on the other with a warning.

Start an app from the venv: `.venv\Scripts\python launcher.py -app deep_flow`.

### Reading the panel

The pinned bar shows one light, `Camera`; `Drops` counts the camera's own drops too, and the log names them as `Camera <id>`; each part's verdict is the `health` at the top of its own group (the camera's, its `sensor`'s, `depth`'s and `imu`'s), the numbers beside it, and which of its messages dropped in the log.

| Readout           | Expected     | When it is off                                 |
|-------------------|--------------|------------------------------------------------|
| Camera            | 60, green    | The log names the camera and the failed check  |
| Video rate        | 60 fps       | The camera or the link is not keeping up       |
| Video latency     | 28 to 29 ms  | Check the link: Ethernet adds about 6 ms       |
| Depth latency     | 42 to 52 ms  | Moves between phases of a run; this is normal  |
| Link              | USB          | Fell back to Ethernet                          |
| Dropped tracklets | 0            | The pose crops do not keep up with the tracker; with `PERSONS` , the warp or the detector skipped the frame |
| Dropped crops     | 0            | The warp or the crop `Script` skipped the frame, or its message was lost |
| Dropped poses     | 0            | The same, or the frame's pose message was lost |
| Dropped depth     | Few per open | Rises with every frame: grey with depth        |

The drops count from the start of the run and stay over a reopen. Dropped depth counts the video frames sent without
their depth, and the depth sent without its video frame: the camera matches each depth to the video frame that went
out before it, by capture time, and holds no frame back (`depth_match.py`). Depth arrives within one frame of its color frame (about 13 ms, see
[what arrives](#what-arrives)), so a video frame counts once a later depth went out, or once two newer video frames
came. A depth frame waits for the first color frame's transformation, so the first few frames at each
open go without depth; a grey frame's is not taken, so with depth every grey frame does. The frames the device's
detector skips show as the video rate against the tracker's, and with `PERSONS` in dropped tracklets.

The camera's group shows its own `cpu`, `memory`, `temperature` and `link_used`, once a second (see [camera load](#camera-load)).

### When the camera is not found

The camera keeps trying by itself, so a reopen right after closing the app needs no action. A problem is logged once, and `delivers frames again` marks its end. While the camera is closed its rates read 0 and its latencies NaN.

| Situation                              | What the camera does               |
|----------------------------------------|------------------------------------|
| No camera found, or it will not open   | Tries again every 1 s              |
| No frame for 5 s while open            | Closes, then tries again every 1 s |
| No first frame within 15 s of opening  | Closes, then tries again every 1 s |
| The pipeline fails on an opened camera | Logs an error once and stops       |

A quick reopen fails at the search, with `no OAK4 found`. In one reopen, 4.6 s after the camera closed, it stayed out of the search for about 8 s and delivered frames 12.4 s after the close.

The last case is a broken setup, such as a missing model archive. A retry changes nothing there, so the log line `pipeline failed, not trying again` means the setup must be fixed.

### In a dark room

Turn on `ir_lights.flood_light`. Without IR light there is almost no depth (see [IR light](#ir-light)). The color sensor does not see IR, so the image does not change.

### Sensor limits

Measured on the color sensor at P720 and 60 fps, by asking for manual values and reading back what the frames report:

| Control         | Low   | High     | Note                         |
|-----------------|-------|----------|------------------------------|
| Manual exposure | 86 µs | 33000 µs | High end from the docs       |
| Manual ISO      | 65    | 16585    | Higher values clamp to 16585 |
| Auto exposure   |       | 16277 µs | At 60 fps                    |
| Auto ISO, seen  | 65    | 5832     | Holds 5832 in a dark room    |

### Auto exposure

Auto exposure is on by default, and these settings in `sensor` shape it, live. Measured in a dark room, where it sits at 16277 µs and ISO 5832:

| Setting                     | ISO   | Mean luma |
|-----------------------------|-------|-----------|
| Defaults                    | 5832  | 24.0      |
| `auto_iso_limit` 1000       | 998   | 10.8      |
| `exposure_compensation` -9  | 2183  | 15.4      |
| `exposure_compensation` +9  | 16585 | 42.4      |

`exposure_region` is in fractions of the frame as the camera delivers it, before the tilt correction and the frame's flags ([The OAKs' sensor controls](../CAMERA.md#the-oaks-sensor-controls)).

### Tilt

`tilt_correction` straightens color and depth for the camera's own tilt and roll, read from its IMU, and `view_tilt` is where the straight image looks; both are a rig camera's, the same on the OAK-D ([CAMERA.md](../CAMERA.md#the-tilt-correction)), and fixed at the start. The grey frame's device warp looks at `view_tilt` too, sizing its frame, and undoes the tilt and roll Straighten calibrated ([CAMERA.md](../CAMERA.md#the-oak-d)); the color frame has no Straighten.

### Recording

Recording and playback are in [RECORDING.md](../../recording/RECORDING.md).

### Measuring

Measure before changing the path. A held frame rate says nothing about latency. With no flags the probe runs the setup at the top of this document.

```
.venv\Scripts\python scripts/oak4_probe.py
```

`--recording FOLDER` feeds the camera a recording at `--fps` in place of its sensor, so every run sees the same video
([Fed a recording](#fed-a-recording)).

The OAK4 can start wrong when it is opened again within 5 s of the last run's end: leave 5 s between runs **(site fact)**.

## Latency

Latency is the arrival minus the message's capture time (`capture_time`), on `perf_counter`.

### Capture time

Every frame and tracklet message is stamped with its moment of capture on `perf_counter` (`oak_device.capture_time`): its timestamp on depthai's clock plus one offset per device, `perf_counter` less `dai.Clock`, read at open. The message's timestamp is the end of the exposure. Tracklets carry their color frame's timestamp, so they get its capture time. Depth comes from the mono sensors, 0.11 ms off its color frame, so `DepthMatch` pairs it with its color frame within `CAPTURE_TOLERANCE` (2 ms, also the depth's `Sync` threshold) and it goes on with that frame's capture time; a depth with no color frame goes on with its own and counts as a drop of the camera's depth. Sequence numbers do not pair them: depth's skip while every frame arrives.

Measured over 90 s, deep_flow's setup (P720 color NV12 at 60 fps, the detector, NEURAL_480, flood light 1.0), USB:

| Measure                                  | Result                                        |
|------------------------------------------|-----------------------------------------------|
| Depth against the nearest color capture  | median 0.11 ms, p95 0.12 ms                   |
| Depth without a color frame within 1 ms  | 4 of 5407, all in the first 30 ms after start |
| Tracklets against their color frame      | same time and sequence number, 5103 of 5103   |
| `perf_counter` minus `dai.Clock`         | −3 µs, std 6 µs, no drift                     |
| Frame interval, stamped at capture       | 16.17 to 16.78 ms                             |
| Frame interval, stamped at arrival       | color 0.5 to 33 ms, depth 2.6 to 28 ms        |
| Exposure, color (auto) / mono            | 0.3 to 16.3 ms / 3 ms                         |

The color and mono sensors are synchronized: they end their exposures together. The middle of the exposure lies half the exposure before the stamp, so a color frame's motion is centered up to 8 ms earlier than depth's at long exposures **(deduction)**. On Windows `dai.Clock` and `perf_counter` read one counter; `capture_time` does not depend on it.

depthai maps the device's clock onto the host's again about every 8 s, in steps of 0.01 to 0.24 ms, measured over three opens of 25 s from the first message. On depthai 3.11 and Luxonis OS 1.45.0 an open could start with a wrong mapping: its capture times drifted ahead of the arrivals until they lay about 0.33 s after now, and the first step of the mapping, about 10 s in, set every stream right at once. On depthai 3.12.2 and OS 1.49.1, whose gate no longer takes a new session before the old one has exited, no open had one. That the update removed the cause is **(deduction)**: at one wrong open in seven, thirteen right ones in a row still come 13 % of the time. A capture time after now cannot be, so `capture_time` warns of it once a run, and the stamp is kept, so the wrong time is fixed where it is made. The offset is read once per open, so a step of depthai's mapping moves the capture times by that step.

Opens each in its own process, deep_flow's setup at P800 (color NV12 at 60 fps, the detector, NEURAL_480, flood light 1.0), USB, 20 s from each open's first message, 2026-11-24. The mapping is the synced stamp less the device's own (`getTimestampDevice`):

| Measure                           | depthai 3.11, OS 1.45.0                        | depthai 3.12.2, OS 1.49.1                         |
|-----------------------------------|------------------------------------------------|---------------------------------------------------|
| Opens                             | 7 backend: 5 straight, 2 after 10 s            | the same 7, and 6 deep_flow runs                  |
| Opens with a wrong mapping        | 1, the second after a 10 s pause               | 0                                                 |
| Its messages after now            | 599 of 1205 color, 2 ms to 9.92 s in           | none, in any stream                               |
| Its latency                       | 29.7, then −326 from 4.5 s, +29.5 ms at 9.93 s |                                                   |
| Its capture intervals, 0.5 to 4 s | 5.8 % longer than the arrivals'                |                                                   |
| Mapping's movement over 20 s      | not measured                                   | 0.33 to 0.80 ms                                   |
| Color, capture to arrival, median | 29.7 to 30.4 ms                                | 26.1 to 26.9 ms                                   |
| First message after the start     | 3.5 to 4.4 s                                   | 3.0 s backend, 5.2 s deep_flow; 4 opens 5 to 37 s |
| Camera listed free after an exit  | not measured                                   | 0.1 to 0.9 s                                      |

Four opens on 3.12.2 took 5 to 37 s to their first message, and in the three whose device list was kept it showed the camera booted, freed and booted again, so their first try failed and the backend's retry got in **(seen)**. The probe read the device list every 0.25 s from another process, which the opens on 3.11 did not have, and that reader crashed inside depthai's `getAllAvailableDevices` while the fourteenth open started; whether the reading made the first tries fail is not known **(deduction)**.

### What arrives

| Stream    | Size          | Rate   | Capture to PC, median (p95) |
|-----------|---------------|--------|-----------------------------|
| Color     | 896x720       | 60 fps | 28.8 (31.1) ms              |
| Tracklets | 640x512 input | 60 fps | 35.4 (38.6) ms              |
| Depth     | 480x300       | 60 fps | 36.9 (46.8) ms, no detector |

Measured with the capture time above. The worst gap between depth frames is 27.5 ms, measured at 900x720 without undistortion. Depth arrives about 13 ms after the color frame captured with it and carries that frame's time.

### Detector size

The detector is 640x512 so a frame goes in at its own 5:4 shape and a player keeps the most rows. The sizes cost the same. The frame is stretched into the detector, never cropped or letterboxed: nothing at its edges goes undetected and the normalized boxes map 1:1 onto the delivered frame, so an aspect mismatch costs detection quality, never geometry. Beside color and depth, about 4 s each, nobody in view, dark room with the flood light on:

| Detector | Color   | Boxes   | Depth   | Rate   |
|----------|---------|---------|---------|--------|
| 416x416  | 28.8 ms | 34.7 ms | 44.5 ms | 60 fps |
| 480x384  | 28.2 ms | 35.4 ms | 41.7 ms | 60 fps |
| 512x416  | 28.4 ms | 34.8 ms | 41.6 ms | 60 fps |
| 640x512  | 28.7 ms | 35.0 ms | 40.2 ms | 60 fps |

### Pose chains

A frame goes to the camera once, fed, and its results come back once: no step of the chain runs on the PC, only the join
of results that have arrived (`SlotJoin`). The depthai-nodes library is not used, as its nodes run on the PC and each
one between two steps of the camera is a trip to it and back.

The pose chain picks its players on the camera, before the crops, as each crop costs a pose: the crop `Script` holds the
camera's own picker ([player_picker.py](player_picker.py), to the per-camera tracker's rule,
[TRACKER.md](../../tracker/TRACKER.md#the-per-camera-tracker)), whose source is in it, and its `max_players` slots, and
picks from every tracklet message. Every tracklet still goes to the PC. The camera is the tracker of its players: the PC
makes them of each frame's crop list and tracklets (`CameraPlayers` in `modules/camera`), NEW as a slot is taken,
TRACKED while its track is found, LOST while not, REMOVED once as the slot leaves the list, and hands them on with the
tracklets (`CameraTracklets.players`), in the message a PC tracker sends.

Both chains run on the camera's own settings, passed to the camera's constructor: `CameraPersonDetectorSettings`
(`confidence`, `overlap`) and, for a pose chain, `CameraPoseCropSettings` (`padding`, the picker's `enter` and `stay`).
A chain without the settings it needs is refused. `DetectorControl` and `PoseCropControl` send them at the open
and on each change, to inputs the nodes read without waiting; nobody is picked before they come. The thresholds judge the
boxes in the frame as it is on the camera: straight at `CAMERA`, as the sensor took it at `PC`. A pose chain is refused at
`PC`: its poses are in the straight image.

The device's tracker ends a lost track after the camera's `LOST_TIME` ([pose_crop.py](pose_crop.py)), 2.0 s, equal to the
OC-SORT tracker's ([TRACKER.md](../../tracker/TRACKER.md#the-oc-sort-tracker)): `add_tracker` sets `trackletMaxLifespan` to it at the camera's
`fps`, as depthai counts the tracker's messages, one per detector run. A detector run the chain skips makes it longer. low_flow
fed `20261130-170446_LowMeasure` at 50 fps, `CAMERA`, two tracks of one loss, no message dropped, 2026-12-01:

| `trackletMaxLifespan` | LOST messages | Last match to REMOVED |
|-----------------------|---------------|-----------------------|
| 50                    | 50, 50        | 1.020, 1.020 s        |
| 100, as set           | 100, 100      | 2.020, 2.020 s        |
| 120, depthai's        | 120, 120      | 2.421, 2.420 s        |

A pose chain detects with `PERSONS`' YOLO26n and tracks on its boxes. Beside them it cuts each player's crop as the PC's
crop step does: the box times 1 + `padding`, filled out to 3:4 with picture, black past the frame, in every
frame (`add_pose_crop` in [pose_crop.py](pose_crop.py)). The box is the tracker's last one, so the pose does not wait for
the frame's own detection: a new player gets its first pose a frame later. A player the tracker has lost is cut at the box
around all the points of the last pose (the camera's own `pose_box`, [pose_box.py](pose_box.py)), as MMPose's real-time pose tracker cuts each next crop, or without a
pose of its own at the last box detected, until the tracker ends it. The crop `Script` takes those points of the gathered
poses without leaving the camera. It lists the frame's crops
with their players' slots and device ids, stamped and numbered as the frame, one list a frame, which goes to the
PC at once, ahead of the points, for the slots of the tracklets (`SlotJoin`), and sends an `ImageManip` each crop's config; a second one
takes the list and the pose model's output of each crop, as the model gives them in the order of the crops, puts their
points into the frame and sends one message a frame (`add_pose_gather` in [pose_gather.py](pose_gather.py)): each player's slot,
device id, crop and 17 points, x, y and score. So the points leave the camera finished; the PC unpacks them (`unpack_poses`) and
hands them on by slot, a message of their own (`CameraPoses`), one for every frame, empty with nobody in it. A frame whose message never came is
handed on as missing ahead of the next one: its capture time is noted from its color frame, and the last players go on
without box and points (`LostPoses`); one whose color frame was lost too is left out. The slots come on
the tracklets from the crop list, as `track_id` (`SlotJoin`), which does not wait for the poses; a frame the Script skipped
has no list, so its tracklets name no slots and its players are LOST for that frame. `crop_rectangle` and `keypoints_in_frame` are the Scripts' arithmetic; their source is in the
Scripts, and their tests hold it against the PC's. The device's crops lie on the PC's to about a pixel of the crop, 3 to 6 levels off, as the PC scales antialiased
**(deduction)**.

The chains detect with YOLO26n, and the mask chains (`POSES_MASKS_L`, `POSES_MASKS_M`) with YOLO26n-seg, whose parser also
gives the frame's mask, each pixel the index of its detection, at the detector's 640x512. Their one-to-one head is meant
to need no non-maximum suppression, and the parser runs none: two boxes on one player start a second track
([TIMING.md](../../perception/TIMING.md#the-trackers-ids-with-yolo26ns-boxes)). So in both chains a `Script` runs it
before the tracker (`add_nms` in [nms.py](nms.py)), at the detector's `overlap`, and labels each detection of the
parser's message with the one it is kept as. With YOLO26n-seg a second `Script` after the tracker takes that message, the frame's tracklets and the newest crop
list up to the frame, and labels each detection with the slot of the player it is: the kept detection the tracker found
a picked player as, and those kept as it (`add_player_masks` in [player_masks.py](player_masks.py)). The message, its
mask untouched, goes to the PC once, one a frame the detector ran on; the PC makes the mask of slots of it and hands it
on (`CameraMasks`, `add_masks_callback`), in the straight image as the tracklets. A player the tracker has lost is in no
mask. The detector is refused outside the pose chain, which alone picks players. Its times are in
[TIMING.md](../../perception/TIMING.md#lowflows-mask-from-the-camera-the-build).

The picks on the camera against the same picker run on the PC over the same tracklets. low_flow fed at 50 fps, `CAMERA`,
RTMPose-l, `max_players` 3, the thresholds widened to the whole width and a tenth of the height, white_space's
`20260924-161443_3_person_long`, camera 0, from chunk 032, scaled to 992x800, 1831 messages, 2026-11-30. The slots a frame
names are the picks of the tracklets one message before it, as the crops are cut by the last boxes:

| Measure                                             | Value                 |
|-----------------------------------------------------|-----------------------|
| Slots named as picked 1 / 2 messages before / other | 1830 / 1 / 0 messages |
| Tracklets with points / of those without a slot     | 4071 / 0              |
| Camera's slot is the PC tracker's                   | 3970 of 3970          |
| Join, clips and pose sets dropped                   | 0                     |

A pose chain poses with the PC's RTMPose, l at 288x384 (`POSES_L`) or m at 192x256 (`POSES_M`) ([l and m](#l-and-m)), compiled
from the FP32 original in 8-bit weights and 16-bit activations (w8a16, [oak4_compile.py](../../../scripts/oak4_compile.py)),
calibrated on 126 crops of players cut from recordings ([oak4_crops.py](../../../scripts/oak4_crops.py)): 4 of low_flow's, frames
40 to 660, and cameras 1 and 3 of white_space's `20260924-161443_3_person_long`. The compile runs here, in
Luxonis's modelconverter image (SNPE 2.41.0). The graph takes the crop's bytes and holds the ImageNet normalization, its
scale in the first convolution's weights.

The graph ends in `decode_simcc` (`with_decode`): its output is each point's x and y, normalized to the crop, and its score,
16 bits each between -1 and 1; a point without score is at -1. What the decode adds has encodings of its own, as the
calibration's crops need not hold a point in the last bin or one without score. The chip's ArgMax gives the first of tied
bins, as numpy's. The archives against `decode_simcc` on the arrays of the same compile without the decode, 2026-11-30:

| Measure                                                     | l            | m            |
|-------------------------------------------------------------|--------------|--------------|
| Coordinates in another bin, 82 crops                        | 0 of 2788    | 0 of 2788    |
| Coordinates whose maximum bins tie                          | 25           | 15           |
| Off within the bin, largest, bins                           | 0.018        | 0.008        |
| Scores off, largest                                         | 0.000023     | 0.000024     |
| Coordinates in another bin, 40 noisy, shifted or dark crops | 0 of 1360    | 0 of 1360    |
| Points at -1, with 0.6 taken off each bin before the decode | not run      | 126 of 126   |
| Round trip of one crop, with / without the decode           | 7.3 / 7.4 ms | 4.2 / 4.4 ms |

FP16 is not used: the chip's fused convolution and activation is off in FP16, and with the fusion off l does not keep up
with 3 players at 50 fps ([l and m](#l-and-m)). The quantizer's own w8a16 gives wrong scores, for two reasons that
`weight_encodings` answers:

- One pointwise convolution needs 16-bit weights (m `stage2.1.blocks.0.conv2`, l `Conv_71`). In m its largest weights, up to
  52, lie on input channels that stay near -0.28, beside one whose input is 10: there the 8-bit step moves the output by 0.23
  at the median, where the output is 0.25 (l: 0.20 and 0.33). In a simulation on the PC it is the only convolution of either
  model whose weights alone, at 8 bit, lose more than a point (every third of the 82 crops, one layer at a time).
- A channel whose weights are about 0 and that has a bias only gets a weight step so small that the bias, at 32 bits in the
  steps of weight times input, saturates: 275 channels in m and 568 in l, most of them in the attention layers (m's first
  attention layer holds at most 0.077 where a bias is 3.3). Such a channel takes the range its bias needs.

Sixteen crops fed straight into the FP16 model, against the FP32 original on the PC, 2026-11-30:

| Measure                                | Camera, FP16 | Camera, FP16, `tanh` | PC, FP16       |
|----------------------------------------|--------------|----------------------|----------------|
| SimCC off FP32, x, median (max)        | 0.011 (0.24) | 0.0006 (0.015)       | 0.0009 (0.022) |
| Maxima off FP32, x, bins, median (p95) | 0 (2)        | 0 (1)                | 0 (1)          |
| Round trip, median                     | 11.4 ms      | 24.6 ms              | not measured   |

The second column has `tanh` in the sigmoid's place. The first activation of one crop, for inputs from -2 to 2:

| Measure                                          | Chip   | FP16 itself  |
|--------------------------------------------------|--------|--------------|
| `Sigmoid` off, mean, at most over the unit steps | 0.0027 | not measured |
| SiLU off, largest                                | 0.0071 | 0.0009       |

Fed at 50 fps, `20261112-130105_show_v2` from frame 600, `CAMERA`, USB, 10 s after 3 s, 2026-11-30, against the PC's
RTMPose-l on its own crop of the same box:

| Measure                                                | Value             |
|--------------------------------------------------------|-------------------|
| Frames sent / back                                     | 650 / 650         |
| Frames with a box, without keypoints                   | 0                 |
| Players compared / with NaN                            | 16 / 0            |
| Points scored 0.5 or more on both                      | 256               |
| Off the PC's, % of the box's height, median (p95), max | 0.25 (1.18), 3.32 |

The pose chain holds 60 fps on one player, fed `20261112-125832_measure_v2` (992x800 NV12 sent at 60 fps over USB, no
depth, no sensor running, straightened on the PC) by the probe, 10 s after 3 s, 2026-11-29, after its
detector and its crop became those above. Latency is send to arrival on the PC, median
(p95); a fed camera runs no sensor, so its load is below live's **(deduction)**:

| Measure                                        | pose chain        |
|------------------------------------------------|-------------------|
| Pose model                                     | Lite-HRNet        |
| Frames sent / back                             | 780 / 780         |
| `dropped_clips`                                | 0                 |
| Messages with boxes                            | 60.0 a second     |
| Messages with keypoints                        | 59.1 a second     |
| `KeypointJoin` joined / dropped                | 780 / 0           |
| Frame latency                                  | 9.0 (10.1) ms     |
| Latency of the boxes with their keypoints      | 25.6 (26.9) ms    |
| Keypoints scored 0.5 or more, in their box     | 8431 of 8437      |
| Chip CPU                                       | 14 %              |

Every frame and every message came back with the stamp of its send and its own number, through the
`Script` node, the chain and the tracker, and the frames compared were the ones sent, byte for byte. The crops'
keypoints land in the delivered frame, on the player in the last frame looked at. With nobody in view (a stretch of 6 s)
The pose chain joins every frame too.

### l and m

The chain picks the pose model on the camera; the PC has the same two models in FP16
([PERCEPTION.md](../../perception/PERCEPTION.md#the-models-and-their-files)). Both fed `20261112-130105_show_v2` as in
[Both chains per step](#both-chains-per-step), one run each, 2026-11-30. Median (p95), ms after the send:

| Measure                                     | l, camera   | l, PC       | m, camera   | m, PC       |
|---------------------------------------------|-------------|-------------|-------------|-------------|
| Warped frame                                | 16.1 (17.1) | 13.1 (14.1) | 17.5 (20.2) | 13.4 (14.0) |
| YOLO boxes                                  | 16.7 (25.5) | 16.6 (19.2) | 17.3 (18.6) | 16.8 (18.7) |
| Pose points                                 | 25.8 (26.7) | 21.8 (23.1) | 18.9 (21.7) | 18.9 (20.4) |
| Pose model's duration                       | not timed   | 9.0 (10.0)  | not timed   | 6.2 (7.3)   |
| Chip CPU                                    | 24 %        | 6 %         | 17 %        | 7 %         |
| Frames back, of 650                         | 650         | 650         | 650         | 650         |
| Off the same model on the PC, % of the box  | 0.30 (1.12) |             | 0.46 (2.00) |             |
| Points 0.5 on both / PC alone / camera alone| 241 / 0 / 0 |             | 214 / 25 / 2|             |

The PC poses one frame in 2. Of the durations only the PC's is measured here. Both of the camera's are FP16.

The FP16 models lose points. SNPE's compiler fuses a convolution with its activation, and the fused kernel is off by an
amount a SiLU multiplies by its input, down to about -80 **(deduction)**. With
`--htp_advanced_activation_fusion=false` the points are FP32's; `--htp_high_precision_sigmoid=true` changes nothing in m,
neither with the fusion nor without. Bounding the SiLU's input removes the loss too, but hides it. 82 crops of show_v2 and of 1, 2 and
3 players, straight into the models, against the FP32 original on the PC, 2026-11-30. None of these crops calibrated the model;
the show_v2 ones are of the player in the calibration's frames, the others of white_space's camera 0, which it has none of.
The round trip is one crop's, at the pose network's profile, and differs by up to 0.5 ms between runs. w8a16 lies further off FP32
than FP16 with the fusion off, and is the faster:

| Model on the camera         | Round trip | Points 0.5 on FP32 alone | Mean score, FP32's | SimCC off, x, median (p95) |
|-----------------------------|------------|--------------------------|--------------------|----------------------------|
| m, w8a16                    | 4.6 ms     | 2 of 1358                | 0.735, 0.740       | 0.0090 (0.037)             |
| m, w8a16 of the quantizer   | 4.6 ms     | 1233                     | 0.193, 0.740       | 0.1170 (0.442)             |
| m, FP16                     | 4.6 ms     | 62                       | 0.717, 0.740       | 0.0234 (0.128)             |
| m, FP16, high-precision     | 4.6 ms     | 62                       | 0.717, 0.740       | 0.0234 (0.128)             |
| m, FP16, no fusion          | 5.4 ms     | 1                        | 0.739, 0.740       | 0.0012 (0.006)             |
| m, both                     | 5.1 ms     | 1                        | 0.739, 0.740       | 0.0012 (0.006)             |
| m, bounded at -10, `Clip`   | 5.1 ms     | 0                        | 0.739, 0.740       | 0.0020 (0.008)             |
| m, bounded at -10, `Max`    | 5.8 ms     | 1                        | 0.739, 0.740       | 0.0012 (0.006)             |
| m, `tanh` in its place      | 6.3 ms     | 1                        | 0.740, 0.740       | 0.0006 (0.003)             |
| l, w8a16                    | 7.8 ms     | 2 of 1380                | 0.769, 0.771       | 0.0070 (0.026)             |
| l, FP16                     | 9.1 ms     | 10                       | 0.773, 0.771       | 0.0119 (0.052)             |
| l, both                     | 11.2 ms    | 0                        | 0.770, 0.771       | 0.0011 (0.005)             |
| l, bounded at -10, `Clip`   | 11.1 ms    | 1                        | 0.770, 0.771       | 0.0016 (0.007)             |

"High-precision" is the sigmoid flag, "both" that flag and no fusion. Fed at 50 fps with 3 players, l with both drops 119 of
650 frames (2 runs) and l bounded 109.

The w8a16 models fed at 50 fps as in the next section and, for show_v2, as above (from frame 600, which the calibration's
frames overlap until 660), against the same model on the PC. Two
runs of l with 3 players, one of the others. No run dropped a frame of 650. Median (p95):

| Measure                           | 1 player    | 2 players   | 3 players          | show_v2, 1 player |
|-----------------------------------|-------------|-------------|--------------------|-------------------|
| l, pose points, ms after the send | 24.8 (26.5) | 26.6 (27.6) | 29.4, 28.9 (33.8)  | 26.3 (27.3)       |
| m, pose points, ms after the send | 17.5 (18.9) | 19.5 (24.2) | 20.8 (25.0)        | 20.2 (22.9)       |
| Chip CPU, l / m                   | 23 / 23 %   | 30 / 21 %   | 34, 32 / 22 %      | 23 / 20 %         |
| l off the PC's, % of the box      | 0.26 (0.62) | 0.41 (1.11) | 0.30 (0.86)        | 0.27 (0.67)       |
| m off the PC's, % of the box      | 0.28 (0.79) | 0.40 (0.94) | 0.33 (0.87)        | 0.35 (1.17)       |
| Largest off, l / m                | 0.91 / 1.56 | 2.47 / 1.40 | 2.78 / 2.16        | 1.25 / 2.04       |
| Points 0.5 on the PC alone, l / m | 0 / 1       | 4 / 7       | 0 / 2              | 0 / 0             |

m in FP16, bounded, fed as that:

| Measure                        | 1 player      | 2 players     | 3 players     | show_v2, 1 player |
|--------------------------------|---------------|---------------|---------------|-------------------|
| Pose points, ms after the send | 16.0 (17.4)   | 25.4 (26.4)   | 27.6 (28.7)   | 21.6 (25.8)       |
| Chip CPU                       | 20 %          | 25 %          | 28 %          | 22 %              |
| Off the PC's m, % of the box   | 0.27 (0.62)   | 0.40 (1.00)   | 0.31 (0.74)   | 0.34 (1.08)       |
| Largest off, % of the box      | 0.89          | 1.56          | 2.16          | 1.89              |
| Points 0.5 on the PC alone     | 0 of 255      | 7 of 478      | 0 of 743      | 0 of 239          |

A frame's points that come between 20 and 26 ms after its send wait for the next frame's upload **(deduction)**, so an
arrival there moves by more than the model's time. With 2 players the crop of the last box against that of the frame's own
**(deduction)** gives the points 0.5 on the PC alone.

### 2 and 3 players

The models of this section are FP16, l's and m's SiLUs not bounded. RTMPose-m Body7 at 192x256 comes from the ONNX that
[export_rtmpose_to_onnx.py](../../../tools/models/export_rtmpose_to_onnx.py) makes of OpenMMLab's checkpoint. Fed at 50 fps over USB, `CAMERA`, 10 s after 3 s, 120 frames looped forth and back, 2026-11-30. The frames are of
white_space's `20260924-161443_3_person_long`, camera 0, chunks 047, 056 and 035, scaled to 992x800, with no lens or
readings; the last column is one player of `20261112-130105_show_v2` from frame 600, straightened. One run each, but two
for l on show_v2. m's numbers are with that archive put in l's place. Median (p95), ms after the send:

| Measure                         | 1 player    | 2 players   | 3 players   | show_v2, 1 player |
|---------------------------------|-------------|-------------|-------------|-------------------|
| l, pose points                  | 25.1 (26.0) | 28.1 (28.8) | 36.9 (37.7) | 20.5 to 25.6      |
| m, pose points                  | 18.0 (20.4) | 19.6 (24.2) | 26.3 (27.2) | 18.4 (20.2)       |
| m, warped frame                 | 13.7 (16.0) | 13.9 (14.7) | 14.6 (16.7) | 15.8 (16.8)       |
| Frames back, l / m, of 650      | 650 / 650   | 650 / 650   | 650 / 650   | 650 / 650         |
| Join dropped, l / m             | 0 / 0       | 0 / 0       | 0 / 0       | 0 / 0             |
| Chip CPU, l / m                 | 24 / 24 %   | 30 / 29 %   | 40 / 25 %   | 25 / 19 %         |
| l off the PC's l, % of the box  | 0.34 (0.84) | 0.46 (1.21) | 0.35 (1.16) | 0.30 (1.12)       |
| m off the PC's m, % of the box  | 0.45 (1.78) | 0.87 (2.25) | 0.58 (1.56) | 0.45 (2.00)       |
| m, largest off, % of the box    | 8.38        | 17.78       | 3.36        | 4.17              |
| m, points 0.5 on the PC alone   | 17 of 255   | 18 of 470   | 11 of 743   | 25 of 239         |

Off the PC's is in % of the box's height, over the points that score 0.5 or more on both. The PC's l runs in FP16 as
low_flow runs it, the PC's m in FP32 on the PC's CPU, so m's row holds FP16 too. Both hold the lag of the last box. m's
mean score on the camera, with 1, 2, 3 players and on show_v2, is 0.74, 0.64, 0.73 and 0.75, on the PC 0.75, 0.67, 0.73 and
0.80. The points against the PC's are of 15 to 44 players in 16 frames. Faster than 50 fps is not
measured with 2 or 3 players.

### Three crops in one call

RTMPose-m with three crop inputs, joined into a batch of 3 in the graph and compiled as the archive is, gives the points of
the archive at batch 1, its scores at most one 16-bit step off, and finishes the last crop 0.2 ms sooner at the median and
1.1 ms later at the p95, so the chain runs batch 1. Each crop has its own `ImageManip`,
linked to its own input of the network, and none of it runs on the PC. Fed at 50 fps over USB, the detector and tracker beside,
the frames through the warp node, 10 s after 3 s, one run each, 2026-11-30. The frames are 120 of white_space's
`20260924-161443_3_person_long`, camera 0, chunk 035, scaled to 992x800, looped; the crops are given per frame, the same in both
runs. Finish is from the crop `Script`'s taking the frame to the last points' arrival in the gather `Script`, on the camera's
clock:

| Measure                                       | Batch 1          | Batch 3        |
|-----------------------------------------------|------------------|----------------|
| Last crop's finish, median (p95), ms          | 8.17 (8.60)      | 7.95 (9.65)    |
| Last crop's finish, longest, ms               | 9.36             | 13.89          |
| Frames with points, of those fed              | 770 of 770       | 770 of 770     |
| Coordinates off batch 1's                     |                  | 0 of 78540     |
| Scores off batch 1's, largest                 |                  | 0.000031       |
| Points with a score off batch 1's             |                  | 483 of 39270   |
| Points 0.5 or more in one run alone           |                  | 0              |

The points off are all in the second crop. In the last 120 frames the crops' pictures of the two runs are byte for byte equal,
and within a run each frame's points repeat to the bit when it comes round.

### Both chains per step

The PC's chain straightened at `PC`, the camera's at `CAMERA` (the pose chain), both fed `20261112-130105_show_v2` from frame
600 at 50 fps over USB, every second frame's tilt 5° further, 10 s after 3 s, one player in every frame, 2026-11-30,
depthai 3.12.2 (`oak4_probe.py`, `--pc` and `--model-chain`). Median (p95), ms:

| Step | PC, duration     | PC, arrival | Camera, duration | Camera, arrival |
|------|------------------|-------------|------------------|-----------------|
| Warp | 1.2 (2.0)        | 12.6 (13.5) | 12.8             | 27.1 (29.9)     |
| YOLO | 4.2 (7.3)        | 16.2 (19.4) | 4.3              | 30.7 (33.9)     |
| Pose | 9.1 (10.9)       | 21.4 (23.1) | 8.1              | 48.5 (51.6)     |

- An arrival is from the frame's send through the camera, so both hold the trip to the camera and back: at `PC` the frame itself arrives at 9.8 (10.2) ms. Neither holds the sensor. The PC's warp arrives once written (`Wait upload finished`, 1.0 (1.7) ms), the upload's copy and launch being 1.3 (1.5) ms.
- The PC's durations are the warp kernel's on the GPU, between two timed CUDA events, and `PersonDetector` and `PoseDetector`'s timers. Its crop is queued in 0.1 (0.4) ms on the CPU; its GPU run is not timed apart, and what of it the pose model waits for is in the pose's duration. The PC was without the render and the segmentation, so its GPU was otherwise idle.
- The camera's durations are depthai's pipeline debugging, a node's main loop less its waits and sends **(deduction)**, summed over the step's nodes: warp 0.7 + 12.1, YOLO 1.4 (scaling) + 2.6 (network) + 0.3 (parser), pose 0.7 (crop) + 7.4 (network). Each is the median of 21 recent medians. Their p95 is not measured, as depthai gives none. The debugging run's arrivals are those of the run without it within 2 ms (27.0, 30.3, 46.7).
- The PC poses one frame in 2 (low_flow's `pose_crop.interval`), 250 frames; the rest are of 500. YOLO is of the frames with a box, 500 in both. The PC's crop is the tracker's predicted box and does not wait for YOLO; the camera's is YOLO's own and does, so its pose arrival holds its YOLO.
- The PC dropped 2 uploads, 1 image set and 2 detections over the 13 s; the durations and the arrivals of the 10 s hold all 500 frames, so the drops fell in the first 3 s **(deduction)**. The camera dropped none. The camera's pose is RTMPose-l in FP16, its points 0.25 % of the box's height off the PC's at the median.

The camera's chain since, on the same feed, each row with the changes of those above it, 2026-11-30. Median (p95), ms:

| Change                     | Warp         | YOLO boxes   | Pose points  | CPU  | Points off the PC's, median (p95) |
|----------------------------|--------------|--------------|--------------|------|-----------------------------------|
| None, 3 runs, two modes    | 24.9 to 28.3 | 27.2 to 30.6 | 36.3 to 48.1 | 40 % | 0.25 (1.18) %                     |
| The color warp on the GPU  | 15.2 (15.8)  | 17.7 (18.7)  | 28.1 (29.1)  | 18 % | 0.24 (1.30) %                     |
| The label filter on camera | 14.1 (15.0)  | 15.6 (16.6)  | 26.4 (27.3)  | 16 % | 0.24 (1.30) %                     |
| Crops by the last boxes    | 16.1 (17.0)  | 16.9 (17.8)  | 26.2 (26.9)  | 17 % | 0.30 (1.12) %                     |
| Pose profile, 2 runs       | 14.5 to 16.7 | 17.0 to 24.4 | 20.5 to 25.6 | 25 % | 0.30 (1.12) %                     |

On the GPU the warp's two nodes take 0.5 and 4.5 ms, off the CPU 0.7 and 12.1. The dedicated backend (`HW`) sends no frame.
The label filter was depthai-nodes' `ImgDetectionsFilter`, a host node: each frame's boxes went to the PC and back before
the tracker and the crop, and their arrival had a p95 of up to 26 ms. The runs of 36 to 48 ms are the CPU warp's
competition for the camera's CPU **(deduction: they went with it)**. With crops by the last boxes the pose no longer waits
for YOLO: on the camera 7.4 to 10.3 ms pass from the frame in the crop Script to its gathered poses (five runs), 8.6 at
50 fps. Its arrival does not show it at 50 fps, as the next frame's upload, 20 to 26 ms after the send, holds up the small
messages **(deduction)**, and over runs it lies between 24.8 and 29.0 ms. The first frame has no crop; after it none of the
500 frames measured lacked one. `20261112-125832_measure_v2` at 60 fps, where a player is found and lost at the edge: 780
of 780 frames back and joined, none dropped, 3 tracklets without a crop. The points against the PC's are those of the PC's crop of the frame's own box, so they
hold the lag of the box.

The pose network runs at the `sustained_high_performance` profile, which the chip has for continuous load (`NN_PROFILE`
in [pipeline.py](pipeline.py)); the detector runs at depthai's default. At the default the clocks settle differently per
run **(deduction)** and the pose comes up to 6 ms later. `CAMERA`, the pose chain, show_v2 from frame 600, 10 s after 3 s,
2026-11-30, the medians of the tracklet messages' arrival with their keypoints in ms, interleaved runs:

| Setting of the pose network                                | 30 fps, runs                                            | 50 fps, runs | CPU at 30  | Warmest reading |
|------------------------------------------------------------|---------------------------------------------------------|--------------|------------|-----------------|
| Default                                                    | 24.5, 31.4, 26.0, 29.1, 29.8, 25.7, 29.3                | 26.1, 26.1   | 13 to 17 % | 27 to 28 °C     |
| Profile `sustained_high_performance`                       | 23.8, 24.1, 23.7, 23.6                                  | 25.5, 25.7   | 15 to 17 % | 27 to 29 °C     |
| Profile `burst`                                            | 23.3, 24.0, 23.3                                        | not measured | 14 to 18 % | not read        |
| Profile `burst`, detector too                              | 24.0, 24.0, 23.5                                        | not measured | 15 to 18 % | 27 °C           |
| Profile `burst`, detector too; priority `high` on the pose | 25.2, 24.0, 23.6                                        | not measured | 17 to 19 % | 27 °C           |
| Priority `high`                                            | 24.5, 29.6, 24.4                                        | not measured | 13 to 15 % | 27 °C           |
| Runtime `dsp`, detector too                                | 29.2, 29.1, 29.2                                        | not measured | 15 to 16 % | not read        |

`burst` is not for a camera that runs continuously. The OS's power profile (`sustained_nn_heavy`) is left as it is: it is
set over SSH on the camera and persists over a reboot (Luxonis's power profiles page). At 50 fps the next frame's upload
hides most of the gain **(deduction)**. A 10 s run does not show what the profile heats up over hours; that is not measured.

### The pose's CPU

The pose network's CPU rises with its time on the NPU, because at the sustained profile one core is busy while it runs: with
l and 3 players 91 to 95 % of a core. That core waits by polling **(deduction)**. It is not the conversion of the crop to
float: the model fed bytes and fed FP16 tensors loads a core alike, and at the default profile, where the conversion is the
same, no core is busy. depthai's backend properties give the profile, the runtime and the priority only, so the wait cannot
be set apart from the clocks. The profile stays: at the default, `balanced`, `low_balanced`, `high_power_saver` and
`system_settings` l does not keep up with 3 players, and m comes 1 to 2 ms later.

Fed at 50 fps, `CAMERA`, 8 s after 3 s, the frames of [2 and 3 players](#2-and-3-players), m bounded, 2026-11-30. `cpu` is
over all 6 cores, busiest the mean of the busiest core of each reading (6 a run); both runs given where there are two, the
drops of 550 frames joined. The rows without a busiest core are from an earlier round of the same day:

| Chain and profile              | CPU          | Busiest core | Pose points     | Dropped |
|--------------------------------|--------------|--------------|-----------------|---------|
| Frames only                    | 11 %         | 29 %         |                 |         |
| `PERSONS`                      | 16 %         | 33 %         |                 |         |
| l, 1 player, sustained         | 23, 29 %     | 42, 39 %     | 25.2, 26.0 ms   | 0, 0    |
| l, 3 players, sustained        | 39, 37 %     | 95, 91 %     | 37.7, 36.7 ms   | 0, 0    |
| l, 1 player, default           | 18 %         | not read     | 26.1 ms         | 0       |
| l, 3 players, default          | 24 %         | not read     | 170.6 ms        | 269     |
| l, 1 player, `balanced`        | 18 %         | not read     | 26.5 ms         | 0       |
| l, 3 players, `balanced`       | 25 %         | not read     | 169.0 ms        | 268     |
| l, 1 player, `low_balanced`    | 19 %         | not read     | 26.7 ms         | 0       |
| l, 3 players, `low_balanced`   | 20 %         | not read     | 115.8 ms        | 88      |
| l, 3, `high_power_saver`       | 25 %         | 37 %         | 187.3 ms        | 315     |
| l, 3, `system_settings`        | 25 %         | 46 %         | 177.2 ms        | 272     |
| m, 1 player, sustained         | 20, 21 %     | 30, 38 %     | 17.3, 20.8 ms   | 0, 1    |
| m, 3 players, sustained        | 26, 28 %     | 47, 51 %     | 27.2, 27.3 ms   | 0, 0    |
| m, 1 player, default           | 17, 19 %     | 26, 30 %     | 18.6, 20.0 ms   | 0, 0    |
| m, 3 players, default          | 22, 19 %     | 34, 31 %     | 28.5, 29.2 ms   | 0, 0    |
| l, 1 player, crop on the GPU   | 25, 21 %     | 45, 37 %     | 22.1, 25.4 ms   | 0, 0    |
| l, 3 players, crop on the GPU  | 37, 39 %     | 94, 92 %     | 37.4, 37.5 ms   | 1, 2    |

The network alone, one crop sent again and again by a `Script` on the camera at 100 a second, 5 s after 2.5 s, two runs:

| Input and profile      | CPU, l       | Busiest core, l | CPU, m      | Busiest core, m |
|------------------------|--------------|-----------------|-------------|-----------------|
| Bytes, sustained       | 11.2, 11.3 % | 54, 62 %        | 7.9, 4.6 %  | 36, 22 %        |
| FP16 tensor, sustained | 7.9, 10.9 %  | 47, 57 %        | 7.9, 4.6 %  | 21, 21 %        |
| Bytes, default         | 5.5, 2.3 %   | 19, 6 %         | not run     | not run         |
| FP16 tensor, default   | 5.3, 2.3 %   | 13, 5 %         | not run     | not run         |

An idle camera reads 1.6 %. The busiest core is of the mean over the run, so a thread that moves between cores shows lower.
The models of this section are FP16, m's bounded. `ImageManip` writes no FP16 frame on this chip, on the GPU or the CPU ("Frame type not supported", all four
types). Its bytes on the GPU cost as much CPU and dropped frames, so the crop stays on the backend depthai picks.

### With the sensor running

The models of this section are FP16, m's bounded. The color sensor and the IMU run as low_flow's live settings ask (992x800 NV12 at 50 fps, undistorted, auto exposure, the
flood light on, the IMU at 5 Hz) beside the fed chain in one pipeline (`--live-sensor`). The frames of the sensor are
counted on the camera and go no further, as a live chain has one source, so its color warp, detector and upload to the PC
run once, on the fed frames. Beside that the feed itself is sent to the camera, which a live chain is not. No player was in
front of the sensor, and a live run with players is not measured. Fed at 50 fps, `CAMERA`, USB, the clips of
[2 and 3 players](#2-and-3-players) 8 s and show_v2 10 s after 3 s, one run each, 2026-11-30. Arrivals are the median (p95) in
ms after the send; CPU is over all 6 cores; the sensor gave 50.0 frames a second and the IMU 4 to 5 messages in every run:

| Model, players     | Pose points, fed | Pose points, sensor | CPU, fed | CPU, sensor | Dropped, fed / sensor |
|--------------------|------------------|---------------------|----------|-------------|-----------------------|
| l, 1               | 20.0 (25.4)      | 25.5 (26.9)         | 25 %     | 30 %        | 0 / 0 of 550          |
| l, 2               | 28.3 (29.1)      | 26.8 (28.3)         | 32 %     | 35 %        | 0 / 0 of 550          |
| l, 3               | 36.3 (48.1)      | 38.3 (41.5)         | 37 %     | 43 %        | 0 / 1 of 550          |
| l, 1, show_v2      | 25.7 (26.4)      | 26.1 (27.0)         | 21 %     | 34 %        | 0 / 0 of 650          |
| m, 1               | 19.3 (20.6)      | 17.2 (18.4)         | 23 %     | 25 %        | 0 / 0 of 550          |
| m, 2               | 26.2 (27.2)      | 21.5 (25.4)         | 23 %     | 28 %        | 0 / 0 of 550          |
| m, 3               | 26.9 (28.1)      | 27.5 (28.7)         | 28 %     | 33 %        | 1 / 0 of 550          |
| m, 1, show_v2      | 25.1 (26.2)      | 24.3 (26.5)         | 26 %     | 23 %        | 0 / 0 of 650          |

The points against the PC's are the fed runs' in every pair. The sensor costs about 2 to 6 points of CPU on the clips (13 and
-3 on show_v2); the arrivals stay within the spread between runs, about 6 ms, as a frame's points between 20 and 26 ms
wait for the next upload **(deduction)**.

### Beside Neural Depth

Neural Depth at `NEURAL_480` runs off the stereo pair beside the fed chain in one pipeline (`--live-depth`), timed from its
own capture, as it has no live color to pair with. Fed `20261130-170746_DeepMeasurement` at 50 fps by deep_flow's settings,
`P800`, RTMPose-l on every frame, flood light 1.0, USB, 20 s after 10 s, one run each but two at `CAMERA` with the models,
2026-12-01, the frame
straightened on the PC (`PC`), or, from a version since changed, on the camera before it goes out (`CAMERA`). Every run has all 1000 depth frames by their stamps,
all 1500 frames back and no drop, and where the pose runs a pose for each of 1000 frames with a player. Median (p95), ms:

| Placement, models, color sensor and IMU | Depth       | Frame       | Pose points | CPU, mean (highest) |
|-----------------------------------------|-------------|-------------|-------------|---------------------|
| `PC`, none, off                         | 29.6 (36.3) | 9.1 (10.2)  |             | 19 (24) %           |
| `PC`, none, on                          | 38.6 (44.9) | 9.1 (10.8)  |             | 32 (34) %           |
| `PC`, pose chain  , off                 | 28.4 (43.7) | 10.3 (12.2) | 16.2 (19.3) | 46 (48) %           |
| `PC`, pose chain  , on                  | 32.2 (44.8) | 10.4 (13.5) | 17.2 (24.0) | 52 (60) %           |
| `CAMERA`, none, off                     | 31.7 (33.3) | 16.4 (18.2) |             | 32 (34) %           |
| `CAMERA`, none, on                      | 29.3 (35.6) | 17.3 (19.3) |             | 36 (38) %           |
| `CAMERA`, pose chain  , off             | 30.6 (33.1) | 15.5 (18.2) | 19.7 (23.9) | 42 (47) %           |
| `CAMERA`, pose chain  , off, again      | 29.9 (36.0) | 16.5 (20.8) | 24.4 (26.2) | 44 (48) %           |
| `CAMERA`, pose chain  , on              | 32.7 (41.3) | 17.8 (27.6) | 24.6 (29.0) | 53 (56) %           |
| `CAMERA`, pose chain  , on, again       | 33.3 (43.3) | 19.3 (28.4) | 25.3 (33.0) | 54 (58) %           |

The depth free-runs beside the feed, so its phase to the uploads differs from open to open: two 75 s runs at `PC` with
the chain, the sensor off, have 33.3 (36.8) and 29.1 (31.9) ms **(the cause a deduction)**.

As built, the image sent unstraightened and the models' copy in BGR, the same runs with the color sensor and the IMU on,
2026-12-01, beside the run of 2026-11-30 they were set against (75 s after 10 s, straightened at `PC`, the color sensor
and the IMU off, the rest alike):

| pose chain  , median (p95), longest        | 2026-11-30, `PC`, off | `CAMERA`, on         | `CAMERA`, on, again  |
|--------------------------------------------|-----------------------|----------------------|----------------------|
| Depth's arrival, ms                        | 28.1 (42.2), 50.1     | 29.0 (38.4), 57.5    | 33.0 (38.1), 49.3    |
| Depth's frames missing by stamp            | 0 of 3750             | 0 of 1000            | 0 of 1000            |
| Frame's arrival, ms                        |                       | 11.5 (15.0), 30.3    | 10.8 (14.0), 25.8    |
| Pose points, ms                            | 17.5 (24.2)           | 24.5 (29.2), 47.3    | 19.1 (31.7), 40.4    |
| Frames with a player found, without a pose | 62 of 3245            | 0 of 1000            | 0 of 1000            |
| Clips, crops and joined frames dropped     | 0                     | 0                    | 0                    |
| Camera CPU, mean (highest)                 | 47 (51) %             | 51 (55) %            | 52 (56) %            |

The depth is within the spread of the rows above with the color sensor on; that its median is above the run of 2026-11-30
comes from the sensor and from the phase **(deduction, from those rows)**. The points wait for the warp, which the run at
`PC` has not **(deduction)**. Live at `CAMERA` and at `PC`, two models, depth on, nobody in view, 15 s each, the whole
`DepthAlignment` is the same, and `dropped_depth` is 11 and 12, the first frames of the open **(deduction)**.

In the `CAMERA` rows of the first table the camera's points are 0.23 (0.59), 1.79 at most, % of the box's height off the PC's model on the
frame the camera sent. Sent unstraightened, with the models' copy in BGR, they are 0.28 (0.88), 3.48 at most, off the PC's
model on the frame straightened on the PC, 2026-12-01, one run as above with the sensor off. The PC's own points move
0.16 (0.59), 1.93 at most, between an NV12 frame straightened and its BGR straightened.

### Frame size

`resolution` sets the delivered frame on USB and `ethernet_resolution` the one on Ethernet. The backend reads the link the camera actually opened on, so a fallback to the other link gets that link's frame. Deep Flow runs `P800` on both (`setup/settings.json`).

With the 640x512 detector and depth, on the probe, about 3 s each on USB and 10 s on Ethernet:

| `resolution` | Link     | Frame     | Color   | Boxes   | Depth   | Rate   | NV12 on the link |
|--------------|----------|-----------|---------|---------|---------|--------|------------------|
| `P720`       | USB      | 896x720   | 28.9 ms | 35.5 ms | 43.4 ms | 60 fps | 464 Mbit/s       |
| `P800`       | USB      | 992x800   | 31.1 ms | 36.1 ms | 39.4 ms | 60 fps | 571 Mbit/s       |
| `P800`       | Ethernet | 992x800   | 37.0 ms | 37.2 ms | 46.0 ms | 60 fps | 571 Mbit/s       |
| `P1080`      | USB      | 1344x1072 | 37.7 ms | 39.2 ms | 43.5 ms | 60 fps | 1037 Mbit/s      |

The link rates are calculated from the frame sizes **(deduction)**, before the chip's row padding. With depth, `P800` comes to 679 Mbit/s and `P1080` to 1145 Mbit/s, so `P1080` does not fit Ethernet's [expected 800 Mbit/s](#link).

`P2160` runs the color sensor's 4K mode and is for USB only; Ethernet takes `ethernet_resolution`. Color alone at 30 fps, no model and no depth, on the probe, 10 s each on USB, auto exposure at 31.9 ms in both:

| `resolution` | Link | Frame     | Color   | Rate   | Worst gap | Chip CPU | NV12 on the link |
|--------------|------|-----------|---------|--------|-----------|----------|------------------|
| `P1080`      | USB  | 1344x1072 | 36.6 ms | 30 fps | 66.7 ms   | 15 %     | 519 Mbit/s       |
| `P2160`      | USB  | 2704x2160 | 66.6 ms | 30 fps | 66.7 ms   | 44 %     | 2102 Mbit/s      |

`P2160` holds 30 fps and comes about 30 ms later than `P1080`; the cause of the extra time is not measured.

### Color path

Capture to PC, mean ms (std), 720x720 at about 59 fps with detector and tracker, without undistortion:

| Path                             | Ethernet   | USB        |
|----------------------------------|------------|------------|
| BGR, then `ImageManip`           | 42.7 (1.0) | 33.9 (0.7) |
| NV12, cropped by the Camera node | 28.8 (0.3) | 24.9 (0.5) |

A color frame takes the NV12 path, with no `ImageManip`; at `CAMERA` the models' copy goes through [the color warp](#the-color-warp). Undistortion adds about 3 ms to it, and [the frame](#the-frame) says why it stays on.

Compare latencies only on one OS version. On OS 1.25.3 NV12 over Ethernet measured 21.9 ms, and the 7 ms difference is unexplained.

### Depth methods

Measured beside color at 25 ms, with the detector, aligned to 360 rows:

| Method               | Input    | Rate     | Depth (ms) | Boxes (ms) | Note     |
|----------------------|----------|----------|------------|------------|----------|
| Neural Depth         | 288x180  | 60 fps   | 26 to 28   | 26 to 28   |          |
| Neural Depth         | 384x240  | 60 fps   | 31 to 41   | 26 to 28   |          |
| Neural Depth         | 480x300  | 60 fps   | 42 to 44   | 35         | Chosen   |
| Neural Depth         | 576x360  | 46 fps   | 139        |            | Too slow |
| Neural Depth         | 768x480  | 26 fps   |            |            | Too slow |
| GPU stereo           |          | 60 fps   | 34         |            | Holes    |
| Stereo FAST_DENSITY  |          | 60 fps   | 36 to 51   |            | Blobby   |
| Stereo FAST_ACCURACY | 640x400  | 60 fps   | 48         |            |          |
| Any stereo           | 1280x800 | Under 60 |            |            | Too slow |

480x300 is the largest size that holds 60 fps. Taking the detector off the camera does not speed depth up. Larger stereo input than 640x400 gained nothing and dropped frames.

Published by Luxonis for RVC4, for comparison:

| Method                 | Size     | Rate   | Latency |
|------------------------|----------|--------|---------|
| Neural Depth           | 480x300  | 60 fps | 50 ms   |
| Neural Depth           | 384x240  | 60 fps | 40 ms   |
| Stereo FAST_ACCURACY   | 640x400  | 60 fps | 35 ms   |
| Stereo FAST_DENSITY    | 640x400  | 60 fps | 39 ms   |
| Stereo FAST_ACCURACY   | 1280x800 | 53 fps | 44 ms   |
| Neural Assisted Stereo | 1280x800 | 54 fps | 71 ms   |

### Work on the PC

The camera thread does no color work: the `SerialUploader` converts, straightens and mirrors on the GPU. On an idle GPU:

| Step        | On the GPU | On the CPU                        |
|-------------|------------|-----------------------------------|
| NV12 to RGB | 0.25 ms    | 0.65 ms, `getCvFrame` plus upload |
| Flip        | 0.02 ms    | 0.5 ms, numpy                     |

The conversion is limited-range BT.601 with nearest chroma, which matches `getCvFrame` to 0.32 of 255. Full range is 8.5 off.

### Link

USB is the link to use. Ethernet carries the whole pipeline at 60 fps, 6 ms later on color (4 to 9 ms over other runs), but it stalled in one run of five. The camera picks its route by id and `link` itself (`find_device`), as depthai's own pick by id takes whichever route it finds first; a camera not on its `link` opens on the other with a warning. Capture to PC in ms, on the probe, with no player in view, in a dark room, with `-sim` running on the PC. Color and boxes are means over the second half of a run; the worst gap covers color and depth.

| Link     | Run  | Color | Boxes | Depth mean | Depth max | Worst gap |
|----------|------|-------|-------|------------|-----------|-----------|
| USB      | 20 s | 28.6  | 34.5  | 42.6       | 48.9      | 32.1      |
| Ethernet | 20 s | 35.1  | 35.9  | 42.6       | 48.2      | 33.0      |
| Ethernet | 20 s | 108.3 | 109.2 | 128.2      | 1676.7    | 4763.0    |
| Ethernet | 30 s | 34.8  | 35.8  | 43.7       | 49.3      | 39.7      |
| Ethernet | 30 s | 34.7  | 35.2  | 47.9       | 52.1      | 35.7      |
| Ethernet | 30 s | 34.8  | 35.4  | 48.4       | 51.3      | 41.9      |

The load on the link:

| Stream                | Rate                      |
|-----------------------|---------------------------|
| Color, 896x720 NV12   | 464 Mbit/s before padding |
| Depth, 480x300 uint16 | 138 Mbit/s                |
| Confidence, uint8     | 69 Mbit/s                 |
| Together              | 671 Mbit/s                |
| Ethernet, expected    | About 800 Mbit/s          |

The stream rates are calculated from the frame sizes **(deduction)**, before the chip's row padding. The Ethernet figure is from the Luxonis docs.

## Camera load

One sample each of `oakctl device stats`: idle, and with Deep Flow running on the camera over USB.

| Reading            | Idle        | Deep Flow   |
|--------------------|-------------|-------------|
| CPU, all 6 cores   | 15.7 %      | 48.3 %      |
| Memory, of 7.55 GB | 0.81 GB     | 1.36 GB     |
| Power, camera      | 3.4 W       | 14.8 W      |
| Power, chip        | 3.0 W       | 7.8 W       |
| NPU temperature    | 28 to 31 °C | 51 to 57 °C |
| Hottest zone       | 37.5 °C     | 62.2 °C     |

The panel's `cpu`, `memory` and `temperature` come from depthai's `SystemLogger` node ([CAMERA.md](../CAMERA.md#the-contract)). It reports no power, no NPU load, and no NPU temperature; those need `oakctl`.

## Player distance

A player's distance can come from the camera's `SpatialDetectionNetwork` or from the PC, as the median of the depth in the middle half of the box. The camera's node costs almost nothing, and the two agree: over 1803 tracklets the camera's `z` minus the PC's median was -1 mm at the median, and 38 mm at p95.

Capture to PC in ms, 30 s each over USB, in a dark room with `flood_light` at full and no player in view. The rows with boxes set the detector's confidence to 0.02, so it reports about one spurious box a frame and the node has work to do. Worst gap covers color, boxes and depth.

| Detector                  | Boxes in frame | Color | Boxes | Boxes max | Depth | Worst gap | Camera CPU |
|---------------------------|----------------|-------|-------|-----------|-------|-----------|------------|
| `DetectionNetwork`        | None           | 29.8  | 36.2  | 53.1      | 45.6  | 36.3      | 48.8 %     |
| `SpatialDetectionNetwork` | None           | 28.5  | 36.3  | 59.7      | 43.3  | 37.2      | 50.3 %     |
| `DetectionNetwork`        | About 1        | 29.1  | 36.4  | 56.6      | 42.9  | 34.7      | 49.5 %     |
| `SpatialDetectionNetwork` | About 1        | 29.2  | 36.7  | 63.0      | 43.9  | 43.3      | 50.4 %     |

The node logs a warning on every frame, because the detector's stretched frame and the depth have different transforms and it remaps points. Its `z` is along the tilted axis. Recordings hold no camera `z`, so `-sim` needs the PC's reading either way.

## The backend

Each camera opens its own device and builds its own pipeline on it, as a depthai 3 pipeline is bound to one device.
The pipeline is built on one frames source, `add_camera`'s sensor output with its control input or `add_clips`'s: the
video output takes it, and the model chain too, at `CAMERA` through the color warp ([The color warp](#the-color-warp)).
It reads the frames, the tracklets and the IMU through queues on the node outputs, on depthai's callback thread,
where they become the contract's and get their capture time. The device runs the model chain its app passes to the
constructor, one of the camera's own list (`ModelChain`, each a list of its archives in `CHAINS` in [models.py](models.py)),
which follows from where the perception runs: in deep_flow `POSES_L`, in low_flow `OFF` at `device` `PC` and
`POSES_MASKS_L` at `CAMERA`; no setting of the camera says so beside it, so the two cannot disagree. `PERSONS` gives
boxes only; in a pose chain a tracklet carries its player's slot, of the frame's crop list, put on it
per frame by `SlotJoin`, by device id.
The join hands the frames on in capture order: a frame waits for both halves, and the newer ones wait behind it. A frame
whose crop list has not come while a newer frame's has, or within `keep` newer frames, goes out with its tracklets
without slots and counts once as a drop of the camera's tracklets (with `PERSONS`, without a join, that counts the numbers missing
from the tracklet messages); one whose tracklets never came lost them upstream, goes out with
nothing and is not counted; a
half that comes after its frame went out is turned away. The two halves come on two queues' callback threads, and the
join hands on each new count under its lock, so an older count never overwrites a newer one. The join is emptied at each open, as a new pipeline numbers
its frames anew; a frame it held with its tracklets counts as dropped. Given a `DepthModel`, with
the depth group's live filters (`DepthSettings`) beside it, it delivers depth as DEPTH frames on the left camera's view, each with its confidence and the `DepthAlignment` that puts
it on the frames' view on the GPU. An NV12 frame goes on packed, so the callback thread does no color work; the
boxes, crops and points go on as the models found them, straight at `CAMERA`, else the uploader and the joins straighten
and mirror them with their frame.

### Fed a recording

`oak4.Camera` given a recording's player as its `clips` (a `ClipSource`) sends the recorded color frames through its
own pipeline, so its model chain and tracker run on them as on the sensor's. Without a sensor it builds no control, no
IMU, no Neural Depth and no IR control. low_flow and deep_flow do so in -sim with `replay` off.

- The frames enter a `Script` node, which forwards each message as it came: an input queue belongs to one node's
  input, where the frames source is linked to several, and a queue per consumer would send each frame several times.
  depthai's own `setMockIsp` plays files itself, past our player.
- Each frame is sent on the player's callback (`ClipInput`), so the camera gets the recording's own rate. The host's
  queue holds one frame and drops the oldest, so a slow chain never holds the player's thread. The frames are numbered
  from 0 at each open; a gap in the numbers that come back counts as a drop of the camera's clips.
- A frame is stamped with its recorded capture, at which the player hands it over, on depthai's clock through the
  open's `clock_offset`, so the stamps are as even as the recording's; with its send where the recording has no times.
  Latencies count from the capture and compare among fed frames only. The frame timeout counts from the send.
- A frame goes in as packed NV12, as the player hands it (`Player(nv12=True)`) and as the camera's own frame comes, so
  nothing converts or scales it. The recording's lens and size go in as its `ImgTransformation`; the camera's lens is
  the recording's, from its clip info, and one that holds none is turned by the rotation alone. At 50 fps the 992x800 frame is 476 Mbit/s to the device and as much back,
  so it is fed over USB **(deduction)**.
- A frame back goes on with its own recorded tilt and roll (into `TiltCorrection`), exposure, ISO and source frame
  (`SourceFrame`, its chunk and number), and the recording's lens and mirror; the sender keeps them by number, as an
  `ImgFrame` takes no exposure and no ISO. A frame without a reading gets the rotation alone, a recording straightened
  when delivered no reprojection. At `CAMERA` the correction follows the reading before the frame is sent, with its warp
  beside it, and the frame back carries that reprojection; a straight recording gets no warp.
- Given a depth group too (deep_flow), the recorded depth goes out beside the color, not through the device. The player
  hands a frame's color and then its depth, so the depth waits under the number of the color sent last (`ClipInput`), not
  under its source frame, which comes again at a loop. When the color is back the depth goes out after it, with its stamp,
  its reprojection and its mirror, the recording's alignment (`ClipInfo`) and its confidence; one that comes later goes
  out at once. A color that never comes back takes its depth along (a drop of its clips); one back without a depth
  is a drop of its depth where the recording holds depth. `DepthFrames` and `DepthMatch` are the live depth's. Fed
  `20261130-170746_DeepMeasurement` and played on the PC from the same frame, the aligned depth is the same to the bit, 7
  frames compared; 712 of 712 frames on the board have their depth, 2026-12-01.
- The first open waits for the recording's `ClipInfo`. A frame of another size than it names is warned of once and not
  sent. Only a sent frame that does not come back in 5 s opens the camera again, so a paused or stopped player leaves
  it open.
- A loop or a seek carries the numbers and the stamps on. The device's tracker sees the video jump, and an id may
  carry over to another player **(deduction)**.

A fed run on USB, low_flow -sim with `replay` off, `PERSONS`, `20261112-125832_measure_v2` (992x800 at 50 fps),
15 s, 2026-11-29:

| Measure                                      | Result                                    |
|----------------------------------------------|-------------------------------------------|
| Frames back / tracklet messages              | 50.0 / 50.0 a second                      |
| Frames sent that did not come back           | 0 of 751, every number and stamp its own  |
| Tracklets against their video frame          | same stamp, 751 of 751                    |
| Send to arrival, frames / tracklets          | 9.3 / 10.4 ms                             |

## The frame

The camera delivers one shape, 5:4 at the sensor mode's rows, so the depth model's 8:5 frame is used further across than a square would. There is no setting for it. The width is a multiple of 16 (`FRAME_WIDTH_ALIGNMENT`) because the iGPU's H.264 decoder hangs on any other width: 900 hangs, 896 and 720 play. A frame of another width cannot be replayed.

Undistortion stays on because aligned depth is always undistorted. Without it, depth misses the frame by about 14 of 360 pixels at its edges. The tilt correction needs it too, since a homography only holds on a rectilinear image.

Lens of the delivered frame, as tagged on a recording, in pixels:

| fx    | fy    | cx    | cy    |
|-------|-------|-------|-------|
| 538.1 | 538.0 | 449.3 | 369.8 |

That gives a view of about 79.6° by 67.6° **(deduction)**; the open's lens line logs the horizontal figure (`rectilinear_field`).

The color frame's lens is the unit's own, read off its calibration at the open, before the pipeline is built (`read_frame_lens` in [calibration.py](calibration.py)): the 3x3 of the part of the sensor the frame is cut from, the most of it at the frame's aspect, centered, scaled to the frame. At every resolution, at 30 and 60 fps, it is the lens the frames' transformation carries, to 0.0002 px (2026-11-29, OAK-4-PRO-W, depthai 3.12.2). Asked at the frame's size, `getCameraIntrinsics` leaves the width's crop out of cx: 37.3 px at 992x800. The grey frame's warp takes the unit's factory lens as one focal (`read_lens_calibration`), and `fov` for a CYLINDRICAL strip. The color sensor spans 95° and the stereo pair 127° (Luxonis docs), so the whole frame has depth. Depth has about 291 rows of real detail inside the 720 rows, since the frame spans about 775 of the 800 mono rows **(deduction)**.

`HORIZONTAL_MIRROR` has no effect on this camera: the flipped frame matches the plain one. So a color frame leaves its rotation and mirror to the PC: the rotation goes into the frame's reprojection, with the tilt correction when it is on (`TiltCorrection`), the mirror on the frame as its flag, and the uploader straightens and mirrors the image, boxes and keypoints to match. The tilt holds at any rotation: it is the optical axis's, whatever the turn about it. The grey frame's device warp takes the rotation and the mirror itself.

## Depth

Neural Depth runs on the camera off 640x400 mono frames and arrives as 480x300 uint16 millimeters on the left mono camera's view, with 0 for no depth. Its confidence comes with it, 480x300 uint8, higher surer, on the 0–255 scale of the `confidence` filter: a `Sync` node joins the two outputs of Neural Depth into one message, as they share one sequence number and timestamp, and the DEPTH `CameraFrame` carries it as `confidence`. Probed with `NEURAL_480`, 100 frames, no IR light, it ran 73 to 255, median 230; the 2.2 % of pixels with no depth at every cut read lower (median 158 against 231) but overlap the valid range, so no one value parts them. The `Sync` node adds no wait: Deep Flow live over USB at 50 fps, 30 s after 10 s, as the panel reads it:

| Depth            | Rate     | Capture to PC, mean | p95     | Max     | Worst gap |
|------------------|----------|---------------------|---------|---------|-----------|
| With confidence  | 50.0 fps | 43.5 ms             | 49.3 ms | 51.0 ms | 20.0 ms   |

which matches the depth alone in [Link](#link) and [Depth filters](#depth-filters). Each depth frame carries its `DepthAlignment`: both lenses and the move from the left camera to the color camera, 3.76 cm sideways, read once from the calibration the frames carry. The uploader puts depth on the color view on the GPU (`DepthAligner` in `modules/perception/upload/depth_align.py`), together with the reprojection and the mirror: each depth pixel goes to its point in space and into the color frame, the nearest point wins where two land on one pixel, and a pixel nothing lands on stays 0. The output is 374x300, the depth's rows at the color frame's aspect (`aligned_depth_size`).

Next to a near object the color camera sees background the left camera could not, so that band has no depth. It is about `538 px × 3.76 cm × (1/Z_near − 1/Z_far)` wide, 12 px for a player at 1 m before a wall at 2.5 m. The black shadow bands beside near objects are this band and the stereo occlusion.

`ImageAlign`, the camera's own alignment and its only one on RVC4, fills part of that band with the near object's depth, so a player grows 10 to 20 color pixels on one side at about 1 m **(measured)**. It also delays depth: capture to PC at 60 fps, beside color, without the detector:

| Depth           | Median  | p95     |
|-----------------|---------|---------|
| Neural Depth    | 36.9 ms | 46.8 ms |
| `ImageAlign`    | 45.0 ms | 51.5 ms |

The alignment takes 0.07 ms of GPU a frame with its copy, as two CUDA kernels compiled at runtime; it matches the GL `DepthAlign` shader (0.13 ms), which matches a float64 reference on captured frames (the same empty pixels, values within 6 mm), but for about one border pixel a frame (`scripts/depth_align_check.py`). Recordings store the depth on its own view with its alignment in the chunk info; recordings made before hold depth already on the color view and no alignment, and play through the same pass.

The uploader hands it on as float32 meters with the confidence on the color view (`GpuDepth`, [PERCEPTION.md](../../perception/PERCEPTION.md)); deep_flow's view stage reads it into the flow's view ([INPUT_THREADS.md](../../flow/INPUT_THREADS.md)), and `ViewDepth` draws it. The colormap matches depthai's `colorizeDepthFrame` defaults: JET on a log scale from 0.3 to 12 m, which puts the detail close to the camera.

### IR light

The camera has two IR lights, `dot_projector` and `flood_light`. Dark room, full brightness, 600 frames, depth read back from a recording:

| Light | Valid pixels | Worst frame | Median step | p95 step | Flicker |
|-------|--------------|-------------|-------------|----------|---------|
| None  | 7.4 %        | 1.1 %       | 51 mm       | 276 mm   | 7.75 %  |
| Dots  | 76.5 %       | 69.6 %      | 36 mm       | 177 mm   | 8.33 %  |
| Flood | 94.4 %       | 90.8 %      | 36 mm       | 252 mm   | 3.20 %  |
| Both  | 95.4 %       | 91.4 %      | 24 mm       | 207 mm   | 2.63 %  |

A step is the change of a pixel's depth from one frame to the next, where both frames have depth. Flicker is the share of pixels that gain or lose depth between two frames. Flood does nearly all the work on valid pixels and flicker; adding the dots lowers the median step.

### Depth filters

`depth` in the camera's settings holds Neural Depth's filters, live. A pixel that fails one reads 0. Dark room, flood light at full, a still scene, about 2 s per row, read at the backend's hand-over:

| Setting              | Rate   | Latency | Valid  | Median step | p95 step | Flicker |
|----------------------|--------|---------|--------|-------------|----------|---------|
| Defaults             | 60 fps | 44 ms   | 93.8 % | 38 mm       | 255 mm   | 3.0 %   |
| `confidence` 200     | 60 fps | 44 ms   | 61.5 % | 25 mm       | 134 mm   | 10.7 %  |
| `confidence` 50      | 60 fps | 44 ms   | 99.1 % | 43 mm       | 389 mm   | 0.3 %   |
| `edge` 100           | 60 fps | 44 ms   | 94.3 % | 38 mm       | 265 mm   | 3.4 %   |
| `temporal_alpha` 0.4 | 60 fps | 44 ms   | 95.6 % | 12 mm       | 86 mm    | 1.3 %   |
| `temporal_alpha` 0.1 | 60 fps | 45 ms   | 95.7 % | 3 mm        | 20 mm    | 1.3 %   |

The two temporal rows have `temporal_filter` on. `near` and `far` cut exactly: at 2 m the depth read 2000 mm and over, or 2000 mm and under. `far` at its top sets no limit.

The filter's latency is the latency of a message: a moving body's depth lags by more, since each pixel is an average of past frames **(deduction)**.

## Tilt correction

For a camera above a big screen, looking down. A tilt is a pure rotation about the camera, so where a pixel lands does not depend on its distance. One reprojection therefore serves color, depth and boxes, with no point cloud and no holes.

A pixel goes `K' R K⁻¹`: a `PerspectiveReprojection` from the delivered flat lens `K`, level by `R`, the tilt and the roll past the rotation, refitted to the frame as `K'` (`PerspectiveReprojection.fitted`, held by `TiltCorrection` in [tilt_correction.py](../geometry/tilt_correction.py)). The frame's rows run opposite to the lens's and the IMU's **(site fact)**, so `TiltCorrection` makes it on the lens with its center row flipped, the opposite tilt and the opposite roll; that the columns do not also run opposite, which would keep the roll's sign, is not checked on the camera **(deduction)**. `K'` refits the picture to the frame, because plain `K` at 30° moves the frame's center by 0.58 focal lengths, about 310 of 720 rows.

Depth pixels move by the reprojection, and their values change too. Depth is measured along the tilted axis, so a standing player of 1.8 m at 30° reads as leaning by 0.9 m. The corrected depth is `z' = z × s`, with `s` the reprojection's depth scale, the distance along the level axis.

| Part  | Where it happens                          |
|-------|-------------------------------------------|
| Map   | `TiltCorrection`, at the IMU's 5 Hz       |
| Color | `ImageUpload`, one CUDA kernel            |
| Depth | `DepthAligner`, two CUDA kernels          |
| Boxes | `corrected_roi` and `corrected_keypoints` |

`H` is rebuilt only when the tilt or the roll moves by 0.25° or more (`TILT_STEP`), since a picture that followed the noisy IMU would shimmer. The color frame that goes to the PC is corrected there. The constructor's `reprojection_placement` says what the camera's models see: at `PC` that frame, as low_flow with the PC's poses, or at `CAMERA` a copy corrected on the camera, as deep_flow and low_flow with the camera's, so they see the straight, mirrored frame the PC's do. Both sides correct by one `TiltCorrection`. The grey frame's is `CAMERA`, its Warp, which warps grey only (Luxonis docs); `PC` refuses at open. `projection` picks the map: `PERSPECTIVE` (deep_flow, low_flow) or `CYLINDRICAL`, on the PC for the color frame and in the device warp for the grey one. `CAMERA` refuses `CYLINDRICAL` on the color frame at open (`check_placement`), which is no homography. It takes depth: the depth is aligned to the frame as the sensor took it, which goes out at either placement.

After a tilt step of 0.25° one depth **(seen; live only)** and a few frames' camera points can use another reprojection than their image; accepted, not worth the code. A possible fix: a short history of reprojections per camera, looked up by each output's stamp, or frames tagged with a warp id.

### The color warp

At `CAMERA` the color frame goes to the video output as the sensor took it, NV12, and beside it through two `ImageManip` nodes to the models (`add_color_warp` in [color_warp.py](color_warp.py)), both on the GPU: to BGR, then the perspective transform, BGR too, black outside. The models see the frame the uploader makes, so what they find is `straightened`; the frame itself carries its `reprojection`, mirror and the sensor's lens, as at `PC`. The detector's resize and the pose crops take BGR as it is, with its full chroma.

- The transform is the PC's own map: `H = K R K'⁻¹` (`PerspectiveReprojection.homography`), the mirror after it, `H · M`. `addTransformPerspective` takes a source pixel to its straight one, its inverse, and counts pixels at their centers, where the map counts edges (`Warp.matrix`). It is cut at the straight image's size, with `setOutputCenter` off, which would otherwise move the picture to the frame's middle.
- An NV12 frame transformed directly comes out with its chroma misplaced, on every backend and whatever type comes out, and its luma right, so the transform takes BGR.
- An exact identity is no transform to the node, which then wrote nothing into the frame; the matrix keeps a perspective of 1e-9.
- Each new reprojection of `TiltCorrection` (`TILT_STEP`) sends a whole config, which the node keeps for the frames after it. Live each node takes the newest frame only and does not block, so neither output holds the other up: frames that wait at the start would wait on, 160 ms of them. Fed, a frame and its own config go in as one message; a `Script` sends the frame to the video output first, then the two to the warp, which takes every one, so no frame is straightened by another's reading ([Fed a recording](#fed-a-recording)).
- Live, a warp that stops does not stop the frames, so the reopen after 5 s without frames does not see it **(deduction)**, as it does not see a stopped detector.
- The GPU's transform writes BGR888i: 400 frames fed at 50 fps all came back, 0.4 to 0.9 BGR levels off the PC's on average, 2026-12-01.

Measured of a version since changed, the warp's output in NV12 and sent to the PC. Fed at 60 fps over USB, `20261112-130105_show_v2` (992x800) from frame 600, a player in view, 10 s after 3 s, every second frame's tilt 5° further, 2026-11-29, depthai 3.12.2:

| Measure                                | `PERSONS` , `PC`   | `PERSONS` , `CAMERA` | pose chain  , `CAMERA` |
|----------------------------------------|--------------------|----------------------|------------------------|
| Pose model                             | none               | none                 | Lite-HRNet             |
| Frames sent / back                     | 780 / 780          | 780 / 780            | 780 / 780              |
| `dropped_clips`                        | 0                  | 0                    | 0                      |
| Send to arrival, frames, median (p95)  | 10.0 (11.3) ms     | 25.0 (27.0) ms       | 25.0 (31.0) ms         |
| Send to arrival, boxes, median (p95)   | 10.4 (11.5) ms     | 26.1 (32.6) ms       | 49.0 (61.7) ms         |
| Camera CPU                             | 10 %               | 36 %                 | 46 %                   |
| Off the PC's frame, BGR levels, median | none               | 1.44                 | 1.44                   |

A straightened frame is held against `straight_image` of the one sent, 16 of each run, at most 1.72 levels off; the frame as it is, through the same nodes, is 1.12 off. At rotation 90, with the mirror alone, with neither and at a tilt of 27° it holds alike, 4 s each. Live at 60 fps (`P800`, `PERSONS`, 600 frames) the capture-to-PC latency is 39.3 ms at `CAMERA`, 28.0 at `PC`, and no frame is skipped after the first.

The picture's height fills the frame's, so every row has picture: the wide end is cropped at the sides and the narrow end leaves wedges without picture beside it. On the 992x800 frame at 30° the narrow end is 518 px wide, so the flow's centered 448x800 window has no black; from about 34° the wedges reach it, and past about 56° a frame corner passes the horizon (`MIN_CORNER_SCALE`) **(deduction, from the lens)**. The angle is not capped, so a mount that is too steep shows as wedges. The feet end is enlarged most and the far end squeezed most, so the far end loses the most detail **(deduction)**. The camera's height above the screen is not corrected in the image, since that would need reprojection and leave holes.

## Recording and replay

How recording and playback work is in [RECORDING.md](../../recording/RECORDING.md); this section holds what is the OAK4's. The format is in [chunk.py](../../recording/chunk.py) and [depth_frame.py](../../video/stream/depth_frame.py). Each chunk is one self-contained `.mkv`: stream 0 color, stream 1 depth, stream 2 the depth's confidence, fixed info in the tags and per-frame readings attached. Recording starts at the first depth frame, and each depth frame is written with the color frame captured with it ([Capture time](#capture-time)), so all streams have equal frame counts. A color frame whose depth never comes is left out. Recordings made before capture times paired each color frame with the newest depth, which was captured one or two frames earlier **(deduction)**. Replay plays a recorded frame's color and depth with one time.

Encoding runs on the iGPU because it does nothing else in the installation **(site fact)**, so recording stays out of the way of the show.

| Stream     | Codec       | Encoder    | Format                                |
|------------|-------------|------------|---------------------------------------|
| Color      | HEVC        | `hevc_qsv` | `video_quality` 24                    |
| Depth      | 12-bit HEVC | `hevc_qsv` | `p012le`, 3 mm steps, 12 m full scale |
| Confidence | 8-bit HEVC  | `hevc_qsv` | grey                                  |

`keyframe_interval` is 50 on all three. Recordings made before 2026-11-21 hold H.264 color; those kept with depth, recorded without a confidence, have a track of 255 in its place.

The streams share `keyframe_interval`, and depth and its confidence have no B-frames, so a seek finds every stream whole. A seek in a chunk goes to a color keyframe, and depth without a keyframe there comes back about 100 mm off. With B-frames depth was also off after a shared keyframe; why is not settled. A recording made with `keyframe_interval` 0 keeps the fault in its depth. Seeks on real recordings, each frame against the same frame read from the start:

| Recording                | Color | `keyframe_interval` | Seeks matched                        | A seek        |
|--------------------------|-------|---------------------|--------------------------------------|---------------|
| A real recording, `P720` | H.264 | 60                  | 15 of 15, color and depth            | 185 ms        |
| `probe_A5_hevc`, `P800`  | HEVC  | 50                  | 15 of 15 in color, depth, confidence | 241 to 310 ms |

The second row is 2026-11-21, a 28.4 s chunk of 1421 frames, read on the iGPU decoder, the median seek per stream.

Depth is lossy. That is acceptable because the fluid spreads and smooths its input and has only 20 to 32 depth layers, so a few millimeters should not show **(deduction)**. On synthetic frames 99 % of pixels are within 11 mm, with a steady offset of about 6 mm. Set depth quality with `-q:v`; `global_quality` breaks at low values, with errors in meters.

### File size

| Source                | `video_quality` | `keyframe_interval` | Color    | Depth    | Together |
|-----------------------|-----------------|---------------------|----------|----------|----------|
| Recorded, 18.1 s      | 18              | 0                   | 7.4 MB/s | 1.8 MB/s | 9.2 MB/s |
| Same clip, re-encoded | 24              | 0                   | 1.4 MB/s | 1.8 MB/s | 3.2 MB/s |
| Same clip, re-encoded | 24              | 60                  | 1.8 MB/s | 2.1 MB/s | 3.9 MB/s |
| `P1080`, recorded     | 24              | 60                  |          |          | 10 MB/s  |

All rows have H.264 color and no confidence. The first three rows are `P720`, and the third is the H.264 setup at that size. The last row is the H.264 setup at `P1080`, and a 60 s chunk comes to about 600 MB; HEVC color makes a `P800` chunk about 17 % smaller ([Encoder load](#encoder-load)). All rows are a dark room, and the color rate at 18 is mostly sensor noise **(deduction)**.

### Encoder load

Synthetic frames, nothing written, on the configuration's PC. Speed is a multiple of real time. These are easy test patterns, so real footage runs slower and larger.

| Stream                  | Encoder     | Speed | Load                      |
|-------------------------|-------------|-------|---------------------------|
| Color, 900x720          | H.264, iGPU | 5.4x  | 18 % of the iGPU encoder  |
| Color + depth, 900x1020 | H.264, iGPU | 5.2x  | 19 %                      |
| Depth, 376x300, 10-bit  | HEVC, iGPU  | 5.9x  | 17 % more                 |
| Depth, 376x300, 12-bit  | HEVC, iGPU  | 5.1x  | 20 % more                 |
| Depth, 376x300, 16-bit  | FFV1, CPU   | 30x   | 13 % of one of 24 threads |

FFV1 is the fallback, exact and on the CPU. The second row is one H.264 picture holding both, which limits depth to 8 bits at a range fixed when recording.

On the real camera, recording: Deep Flow live over USB at 50 fps, `P800` color 992x800, `video_quality` 24, `keyframe_interval` 50, color, depth and confidence encoding at once on the iGPU, 28.4 s each, started 10 s after the first frame, the two back to back on 2026-11-21. Load is the UHD 770's engines in Windows' GPU Engine counters, 17 samples, mean; QSV's encode shows on its 3D engine and VDBOX (VideoDecode):

| Color | 3D engine | VideoDecode | Queues, max                 | Dropped | Frames, 3 streams | Chunk   |
|-------|-----------|-------------|-----------------------------|---------|-------------------|---------|
| H.264 | 29.7 %    | 5.0 %       | writers 1, recorder 2       | 0       | 1418              | 87.1 MB |
| HEVC  | 36.0 %    | 4.1 %       | writers 1, recorder 1       | 0       | 1421              | 72.4 MB |

HEVC adds about 6 points and leaves the 3D engine about 63 % free, so color records in HEVC; the chunk comes out 17 % smaller.

### On the real camera

A 10 s recording at `P720` and one at `P1080` each held 60 fps with the recorder's queues at 1 or less, and gave 600 frames in both streams with 600 metadata lines. At `P1080`, color was 36.8 ms and depth 46.9 ms while recording.

The iGPU decodes both `P720` streams together at more than 670 fps color and 1700 fps depth. It plays both `P1080` streams together at real time, 600 frames each, and a seek to frame 240 matched the full read exactly in both.

### Detector in replay

low_flow on `device` `PC` finds players on the PC with [`PersonDetector`](../../perception/person/person_detector.py). Its resolution, which the app passes it, is that of `PERSON_DETECTOR_ARCHIVE` on the camera, and its `runtime` picks ONNX Runtime or TensorRT. It takes the uploaded images (`GpuImage`), so a frame goes to the GPU once: both runtimes stretch it into the model on the GPU and hand back only the box and person rows. The uploaded image is straightened, so the boxes are found in the straightened frame and need no `corrected_roi`, where the camera's detector looks at the frame before the correction.

Time per frame on an empty `P1080` frame, 500 runs each, batch 1, FP32, GPU otherwise idle, with the frame resized and converted on the CPU:

| Resolution   | ONNX, back to back | TensorRT, back to back | ONNX, at 60 Hz | TensorRT, at 60 Hz |
|--------------|--------------------|------------------------|----------------|--------------------|
| `R640X512`   | 5.6 ms             | 4.6 ms                 | 10.1 ms        | 9.0 ms             |
| `R512X416`   | 4.6 ms             | 4.0 ms                 | 8.4 ms         | 8.1 ms             |
| `R480X384`   | 4.3 ms             | 3.6 ms                 | 8.2 ms         | 7.4 ms             |

The times cover the preprocessing, inference and decoding; with the preprocessing on the GPU they are not measured. At 60 Hz the GPU drops to idle clocks between runs, which nearly doubles them, and the slowest frame at `R640X512` was 20.1 ms on both runtimes. Back to back, the slowest frame at any size was about 8 ms. Both runtimes find the same players on a photo of people, with scores within 0.001 and boxes within 0.03 px. ONNX Runtime stays the default, as TensorRT saves about 1 ms and shares the GPU with the other TensorRT models.
