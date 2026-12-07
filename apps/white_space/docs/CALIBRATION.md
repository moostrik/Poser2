# White Space — Calibration

How the cameras, the fixture in beam mode, the fixture in projection mode and the sound agree on
where something is. Companion to `TRACKING.md` (the tracker's numbers here; how detections become people is `modules/tracker/TRACKER.md`), `STATES.md` (the
choreography) and `LAYERS.md` (the layers).

- The Steps come first; everything after them is reference, for when a step fails.
- Everything here is code-verified unless marked **(site fact)** — told by the operator — or
  **(deduction)** — follows from the facts, not checked on hardware.
- Operator-facing angles are degrees, 0–360, counter-clockwise seen from above. The code keeps
  radians internally and on the wire.
- The fixture firmware is never changed. Everything is modelled and corrected app-side.
- Setting paths are written as they appear in the settings file (`camera.camera_health.mount`); `cam_N` means
  each of `cam_0`…`cam_3`.

---

## Steps

Calibrate in this order. Cameras first: everything else is tuned against the frame they define.

0. **Place by the layout.** Camera 0's sector starts at the connection side; speaker 0 stands on
   it; all numbered counter-clockwise. Placement is the room-side calibration — there is no camera
   offset to turn instead. See *Layout*.
1. **Cameras.**
   - Set `fov`, `resolution`, `view_tilt` and `frame_height` in the settings file — `view_tilt` from
     the table under *Tilt — derived from the build*, `frame_height` from *The lens* — aim the tripods
     at that tilt, and relaunch. All of them are baked in when the devices open; each camera's lens is
     its own factory calibration, read at every open.
   - After mounting or moving a tripod, press `camera.straighten`, then save the settings file: each
     camera's warp is rebuilt from the tilt and roll its IMU reads at the press (*The mount readout*).
     Until then a camera is uncalibrated: its warp undoes tilt 0 and roll 0.
   - Read the open log: per camera one `lens:` line (its field and center offset, which must match
     the table under *The lens*) and one `frame:` line (the delivered size, the
     elevation window, the horizon row, the rows covered).
   - Read the pinned badge (`camera.camera_health.health`). It must be green, 10 s after the start. When it
     is amber or red the log names the camera and the failed check, and for the mount the camera row the axis: each view shows how far its tilt
     and roll moved since the open, red past 0.25°; press Straighten and save.
   - Level each camera against a spirit level, read its tilt and roll, type them into
     `camera.cam_N.imu.zero_tilt` and `zero_roll`.
   - Look at the panorama row (always on; `render.panorama.parts` says which pieces draw). With
     someone standing near the middle of the room, the overlaps must coincide at head and knee
     height. If not, see *Reading the panorama*.
   - Tape at 50 cm on the wall in front of each camera: it must sit on the green horizon line. See
     *The horizon check*.
   - Set `render.panorama.focus_radius` to the `tracker.rig.parallax_radius` read-out.
   - The metres, last of the camera step and the only part needing a person to walk: turn
     `tracker.foot_offset` until the label's `H` stops drifting as they walk out, then read `H`'s value
     to check `rig.camera_height`. Tape confirms it: standing on R 1.5 or R 3.5, the mark's foot tick
     must land on that edge of the zone band. See *Calibrating the metres*. The metres decide the far
     edge and the read-outs; no bearing or link depends on them.
   - Seam settings: read the fields as one person crosses a seam. See *Reading the fields*.
2. **Playhead offset** — `light.playhead.pulse_offset`. Beam mode (IDLE is fine), one person stands
   still; adjust until the flash fires as the beam crosses them.
3. **Projection offset, then interlace** — `inout.osc_light_sender.projection_offset`, then
   `.interlace`. Projection mode; a static line at the person (`pose_instrument`) must land on them
   — never the moving playhead line. Then adjust the interlace until a thin line is single on the
   wall, not doubled.
4. **Speakers** — nothing to tune when placed by the layout. In IDLE, Max voicing `/global/playhead`
   must follow the beam around the room.

Steps 2 and 3 may be done in either order.

Re-check without re-tuning: a spin-up (the projected playhead line continues where the beam was);
the flash on the first person at IDLE → INTRO; the sound on the beam.

| step         | settings                                     | readout                                   | passes when                                   |
|--------------|----------------------------------------------|-------------------------------------------|-----------------------------------------------|
| 1 cameras    | frame constants, `tracker.*`, `focus_radius` | open log, *Mount*, camera row, panorama   | every check in step 1                         |
| 2 playhead   | `light.playhead.pulse_offset`                | `beam_flash`, `/pose/N/playhead/offset`   | flash on the person; offset 0 at the crossing |
| 3 projection | `projection_offset`, `interlace`             | projection mode, `pose_instrument`        | static line on the person; single line        |
| 4 speakers   | `speaker_offset` (0)                         | IDLE, Max voicing `/global/playhead`      | sound follows the beam                        |

There is no gathered calibration panel. Each setting stays with the code that applies it: the pulse
offset with the playhead under `light`, the projection offset and interlace with the sender under
`inout`, `speaker_offset` with the sound sender, the camera constants under `camera`.

**Units.** Degrees for every angle an operator reads or turns, in 0.1° steps (one projection pixel);
`speaker_offset` in steps of 1, since a speaker stand is not placed to a tenth of a degree. The
interlace is not an angle: the firmware shifts an integer pixel index, so it stays in pixels (±10 px;
1 px is 0.1°).

---

## Theory

### One frame: azimuth

Every position in the system is an azimuth, an angle around the room. There is one azimuth frame,
and azimuth 0 is the center of the connection side of the cube (see *Layout*).

The cameras produce it:

    azimuth = target_fov · cam_id + local_angle − fov_overlap

(`camera_local_to_azimuth`, `modules/tracker/panoramic/projection.py`), so azimuth 0 is the start of
camera 0's sector. There is no camera offset: the cameras are placed so that sector starts at the
connection side. Placing them carefully has to be done anyway, and a knob would invite skipping it.
If the flash is off in a room, move a camera, don't turn an offset.

That formula is the whole of it at `camera_radius = 0`. The cameras sit 0.36 m out, so the tracker
adds a parallax term at one assumed depth, `tracker.rig.parallax_radius` (R 2.1, derived from the
zone); why a fixed depth and not the measured distance is in `modules/tracker/TRACKER.md`, *Why the azimuth does
not use the measured distance*.

A person's bearing leaves the tracker as their world azimuth (at a seam, a blend of both cameras'
views: `modules/tracker/TRACKER.md`, *Each tick*) and becomes the pose's `BBoxAzimuth`; `AzimuthExtractor` derives
from it the pose's `Azimuth`, at the eyes, which is what the installation places a person at. The playhead is
an azimuth; every layer draws at a normalized azimuth (`normalize_azimuth`: azimuth / 360, × 3600
gives the pixel); every angle Max receives is an azimuth.

### Direction

The bar turns counter-clockwise seen from above (site fact). The firmware's sample counter advances
with the bar and a pixel index is that counter, so azimuth increases with the bar.

On the camera side azimuth increases with the image column, and every camera has `reprojection.mirror` set
(`INIT`) — so the columns run counter-clockwise too, and the cameras are numbered counter-clockwise
(deduction: the installation works, and an offset can shift a mirrored frame but never un-mirror it).
A mirror is invisible with one person — one crossing per turn can always be phased in. Checking it
needs two people, or one walking along the sweep.

### Two modes, two offsets

The fixture puts light at an azimuth by two mechanisms. Both restart at the same reference: the
sensor pulse, once per revolution, when a reflective line on the head passes the sensor.

- **Beam mode** — commanded below `FIXTURE_PROJECTION_RPM` = 200 rpm (the firmware's `SLOW` flag).
  The four beam lights are seen as beams. The pulse says where the bar is; the playhead tracks it; the
  playhead offset turns "angle since the pulse" into the front beam light's azimuth. It is tuned where it
  is visible — the flash landing on a person — so it includes the loop's delay at that speed, which
  is correct because it is tuned at the speed it runs at.
- **Projection mode** — commanded at or above 200 rpm. The bar is a blur and the image is painted
  from the firmware's own counter, restarted at the pulse, with a fixed quarter turn built in
  (`TEST = 900` px in `firmware.cpp`, applied in `loop1`). The projection offset rotates the authored
  projection into that counter's frame. It is tuned on static content.

The fixture switches mechanism on the commanded rpm the moment it receives it (`loop` sets `SLOW`
from `RPM`), regardless of the bar's actual speed.

**Why the projection offset is never tuned on the moving playhead line.** Tuning the pulse offset
makes the flash land on the person, so the internal playhead leads the visible beam by exactly the
loop's output delay. The playhead is never reset at spin-up, so it keeps that lead, and the projected
playhead line reaches the wall one output delay later — exactly where the beam would have been. So
the playhead needs no offset of its own in projection mode, and tuning the projection offset onto the
moving line would rotate the whole projection by that delay. (The firmware applies a frame on the next fast
revolution, so the line may lag up to one light tick more (31 ms at the studio settings file's 32 fps) — a degree or two, within the half playhead step
(3.6° at 36 rpm) the flash tick can sit from the person; deduction.) The hit and the sound fire on the internal playhead in both modes, so their timing
against the light matches too.

**Why they sit at opposite ends of the pipeline.** The playhead offset corrects a measurement coming
in — the flash, the hit, the state machine and the sound all consume it, so it is applied at the
source. The projection offset corrects an image going out — nothing reads the rotated value back, so
it is applied in the light sender. The two are independent; neither has to be tuned first.

### The relation between the offsets

A readout, not a step. With θ the front beam light's azimuth at the pulse and *d* the loop's output delay:

    projection offset = 90° − θ              (the 90° is the firmware's TEST = 900 px of 3600)
    playhead offset   = θ + d·rpm·6          (rpm·6 = degrees per second)
    sum               = 90° + d·rpm·6        θ cancels — the sum checks both at once

This build: 262.8° + 198.0° = 100.8°, so θ = 252° and the 10.8° residual is the delay — 50 ms at
36 rpm, or 42–58 ms given the 3.6° slider both were tuned on. That is about what a fall message, a
light tick and a frame on the wire cost.

### Interlacing

In projection mode each channel is painted twice per revolution: by the beam light on one end of the bar
and, half a turn later, by the beam light on the other end reading the pixel 1800 further on (`loop1`). The
two arms' LEDs are mounted out of phase, so one arm's LEDs fill the other's gaps (site fact) — the
two halves interlace into one image. That only works if the beam lights are exactly 180° apart and the blue
pair exactly a quarter turn from the white; a degree off shows as a doubled line. The four interlace
values (`inout.osc_light_sender.interlace`, sent as `/WS/o/0..3`, firmware `cor0..3`) shift each
beam light's readout by a few pixels so the whites interlace, the blues interlace, and the blue image sits
on the white. Projection mode only: below 200 rpm `loop1` writes pixels 0 and 1800 without them.

### Sound inherits the frame

Every position Max is sent is already an azimuth, so Max cannot disagree with the cameras through
anything in this repository; the only question is where speaker 0 stands, which the layout settles.
Max inherits the state machine's timing from the playhead offset: the hit that starts INTRO is the beam
crossing a person.

---

## Layout

The base is a cube holding the motor and electronics, with every connection on one face — the
connection side (site fact). It is the one physical reference the fixture carries everywhere, so the
layout is defined from it. Drawing: `White Space Layout Sheet.pdf` in this folder (A the room, B the
machine).

- **Azimuth 0 is the center of the connection side**, increasing counter-clockwise.
- **Cameras on the corners**, pointing diagonally outward, 15 cm beyond the cube's corner (lens
  0.36 m from the axis, 0.50 m up). Camera 0 at the corner counter-clockwise of the connection side,
  then counter-clockwise. Camera *i* points at 90·*i* + 45, so every seam is a face center. The 15 cm
  keeps the speakers out of frame: the nearest speaker corner is ≈76° off a camera's axis, outside its
  63.5° half-field. The left lens sits 37.5 mm off the tripod thread — put the lens on the corner line.
- **Speakers parallel to the faces, 10 cm off them**, pointing out, not touching the fixture (site
  fact). Speaker 0 on the connection side, then counter-clockwise, so Max needs no constant.
- **Everything numbered from 0**, counter-clockwise from the connection side: `cam_0`…, `/pose/0`…,
  `white_0` / `blue_0`. (The firmware's comments count beam lights from 1; internal only.)

        face:   spk 0 (az 0) — connection side · seam cam 3 | cam 0    corner: cam 0 (→ 45)
        face:   spk 1 (az 90)                  · seam cam 0 | cam 1    corner: cam 1 (→ 135)
        face:   spk 2 (az 180)                 · seam cam 1 | cam 2    corner: cam 2 (→ 225)
        face:   spk 3 (az 270)                 · seam cam 2 | cam 3    corner: cam 3 (→ 315)

**What the layout buys:** the two offsets are not per-venue tunings. The playhead offset encodes where
the reflective line sits on the head relative to the front beam light, plus the loop delay; the projection
offset encodes the same plus the firmware's quarter turn. Both are properties of the build. Re-tune
them only after the head, a strip or a lens has been remounted; in a new room, correct the placement,
not the offsets.

---

## Camera

**Role:** defines the azimuth frame. Nothing aligns the cameras; everything aligns to them.

### Hardware

Luxonis OAK-D Pro W; the app's `sensor` group is a mono one (`OakSensorSettings`), so it uses the left mono camera only (`add_sensor`,
`modules/camera/oakd/pipeline.py`): OV9282 W, global shutter, 1280 × 800, lens 127° × 79.5° by the
spec, a little more by the units' own calibrations (see *The lens*). The lens maps angle linearly to
radius (equidistant): the factory calibrations confirm it to 0.5 % out to 75° off axis, and the warp
relies on it. The sensor table for every OAK variant in use, with Luxonis links, is in
[CAMERA.md](../../../modules/camera/CAMERA.md#the-lens); opening a device logs the sensor behind each socket and its lens.

The mono sensors carry an IR filter and do not see the light show (site fact); they use the 940 nm
flood (`camera.flood_light`). Keep the dot projector off. `camera.auto_exposure` applies to
all four.

### The camera frame

The warp (`warp_reprojection`, `modules/camera/geometry/warp.py`) delivers a levelled, cylindrical
frame: a column is one azimuth at every height, a row is one elevation at every column, and the rows
are spaced by the tangent of the elevation. Column = azimuth is what the tracker assumes. Tangent rows
are for the pose: a narrow band of columns is then exactly a level pinhole camera panned to that
bearing, which is the kind of picture the detector and the pose model were trained on, and a body
keeps its proportions at any height in the frame. Rows linear in elevation would shrink a metre at
40° up by 41 % against eye level, 67 % at 55°.

A straight line is curved unless it is vertical or at the horizon. A ceiling edge `H` above the lens
on a wall `D` away sits at elevation `atan(H · cos b / D)` at bearing `b`: highest straight ahead,
falling toward the sides by tens of degrees. That is the projection, not a fault. The checks are a
vertical edge (one column, anywhere) and tape at lens height (one row).

Seven constants at the settings file root define the frame, all `INIT` — baked in when the devices open, so
changed by editing the settings file and relaunching:

- **`fov`** — 127°, the azimuth span of the delivered frame, quoted for the full sensor width. A
  contract, not a lens fact: `main` hands it to every camera with its projection, `CYLINDRICAL`
  (`PROJECTION`); the tracker's `cam_fov`, the overlaps and the azimuth of a column all
  follow from it. Each camera owns `target_fov = 360 / num_cams`; the excess is overlap shared
  with its neighbours. It must not exceed a unit's lens field (*The lens*) or the edge columns read
  past the sensor and go black; the warp warns.
- **`resolution`** — `P720` or `P800`. P720 is a pure vertical crop of the 800-row sensor, so the
  horizontal field and the whole column-to-azimuth mapping are identical; only the bottom of the
  window moves (4° higher, so the feet run out of frame sooner).
- **`frame_height`** — the rows of all four frames, shared by the cameras, the tracker and the render,
  a multiple of 16: 1152 at P800 and `view_tilt` 16. It is set to hold the sensor's full reach of the
  units' own lenses (`full_frame_height` in `modules/camera`: 1136 to 1168 for the four), and kept, as
  a recording's frames have its size. The rows are tangents, so the full reach needs more of them
  than the sensor has. Any other height costs, per
  direction: too many rows give a flat black bar of dead pixels across the top (113 rows at tilt 0
  with 960); too few cut the center of the top, the raised-arm zone on each camera's axis (4.5°,
  45 sensor rows, at tilt 15 with 848), while the sides, which never reach that high, lose nothing.
- **`view_tilt`** — where the straight image looks, in degrees, positive = up, the app's own, handed to
  all four cameras as they are made: the
  window and the frame height follow it. The warp undoes each camera's own tilt and roll, its IMU's
  (*The mount readout*), so a tripod a degree off still gives the window `view_tilt` names.

**The window is pinned at the bottom.** The last row is the sensor's lowest reach on the center column
— `view_tilt − 35.7°` at P720, `view_tilt − 39.6°` at P800, the reach of the nominal lens the window is sized by — and the rows run
upward from there for the frame's height. It is pinned there because the feet are what
the tilt rule pins — the floor-plane distance reads off the feet — and because the tangent spends its
rows at the top. At the full-reach height the top row is the sensor's top on the center column:
−20.1° to +52.3° at P720 and tilt 15 on 960 rows, −23.2° to +57.3° at P800 and tilt 16 on 1152. The
horizon is therefore not the center row: row 747 of 960 and row 894 of 1152 respectively
(`horizon_row` ≈ 0.78), and `frame_window` (`modules/camera/geometry/frame_window.py`) is the one place that turns a row into
an elevation or back. The open log prints the window per camera.

**Black is where the sensor did not look.** The sensor is a rectangle in the lens's own projection,
and that is not a rectangle in azimuth/elevation, so no rectangular window fills without cutting.
Tilting up lifts the center column by the full tilt but the edge columns by less, so the sensor's
reach falls toward the sides (the table under *Tilt — derived from the build*), and the tangent rows
magnify the difference at the top: at P720, tilt 15, 960 rows the center column is covered top to
bottom, the seam columns (45° off axis) from row 139, the edge columns from row 256 — a black arch
across the top, deepest at the sides. `frame_coverage` says exactly which rows each column carries,
and the open log summarises it (center, seams, edges). Downstream asks it rather than assuming the
frame's top row: a raised arm near a seam is judged against what the camera could see there.

The projection is `CYLINDRICAL`, as `main` hands it (`PROJECTION`), and `reprojection_placement` `CAMERA` on every camera here: a column is a
bearing, and each OAK-D straightens on the device.

### The lens

Read off the four units' factory calibrations (mono CAM_B, 1280 × 800; the factory model is a pinhole
with a rational distortion polynomial, and on these lenses that polynomial keeps radius linear in
angle to 0.5 % out to 75°, so its focal and center are the equidistant lens):

| unit                  | focal px/rad | center x | center y | field across 1280 px | under a mean |
|-----------------------|--------------|----------|----------|----------------------|--------------|
| cam …F124D9D600       | 575.4        | 615.2    | 409.9    | 127.5°               | **1.4°**     |
| cam …110AD3D200       | 567.2        | 634.3    | 407.6    | 129.3°               | 0.5°         |
| cam …31DDD2D200       | 566.7        | 632.6    | 411.7    | 129.4°               | 0.5°         |
| cam …1136D1D200       | 565.0        | 634.5    | 410.3    | 129.8°               | 0.6°         |
| the `fov = 127` model | 577.5        | 639.5    | 399.5    | 127.0°               | —            |

Modelling the lens as `fov` reads bearings ~1° short toward the seams — the constant sideways offset
in the overlap in the fault table under *Reading the panorama* — and puts the horizon 10 px ≈ 1° too
high, which is ≈ 1 m of distance error at 5 m (`TRACKING.md`, *Distance and height*).

So each camera's warp uses its own lens, read from its factory calibration at every open, and logs
it (`lens:`). The last column is each unit's largest bearing error under one lens for all four, their
mean (focal 568.6 px/rad, center −10.5 / +10.5 px): unit F124's optical center sits 24 px left of the
frame center, so a shared lens leaves it 1.4° off at its azimuth zero. A replaced unit brings its own
calibration; nothing is typed in.

The frame is the same for all four (`frame_height`, *The settings*): 1152 rows at P800 and
`view_tilt` 16. The units' own lenses need 1136 (F124), 1152 (110A) and 1168 (31DD, 1136) rows to
carry every sensor row on the center column (`full_frame_height`), so two units lose at most 16 rows
at the frame's edge **(deduction, from the geometry)**.

The tracker's other constants, under `tracker.rig`: `camera_radius` (R 0.36 m — how far each lens sits
from the fixture axis, like every figure here), `camera_height` (0.50 m), and the tracked zone
`zone_min_radius` / `zone_max_radius` (R 1.5 – R 3.5). The first two are measured with a tape, the
zone is decided and then taped; none is tuned. The seam settings are in `TRACKING.md`, *Seam
settings*. There is no distortion correction and no person-height assumption: the projection is fixed in
the warp, and distance comes off the floor plane.

### Tilt — derived from the build

`view_tilt`, and the tripods' aim with it, is derived, not set by eye, from the lens height, the camera
radius and the R 1.35 m inner circle (site decision).

The reference person is 1.8 m, with an overhead hand reach of 2.2 m — raised arms are content the pose
reads. On the R 1.35 m circle, on a camera's axis, they stand 0.99 m from the lens, which puts their
hands at +59.8°, head at +52.7° and feet at −26.8°. A camera aimed up by `view_tilt` sees from
`tilt − 39.2°` to `tilt + 41.3°` on its center column (P800 with the four units' mean lens; 35.1° and 37.3° at
P720 — the sensor's own vertical field, which the frame delivers in full at the derived
height); fitting hands and feet at R 1.35 would need 120° of it, against 80°. So the tilt is a
trade, and it is resolved in favour of the top: losing the feet degrades the distance estimate (it
extrapolates the box bottom), losing the arms loses a gesture outright.

**The rule:** the feet are in frame from R 1.5 m — the inner edge of the tracked zone (R 1.5 – R 3.5)
— and all remaining room goes to headroom.

| `resolution` | sensor field | tilt         | hands from | head from | feet from |
|--------------|--------------|--------------|------------|-----------|-----------|
| **P800**     | 79.4°        | 13           | R 1.655    | R 1.35    | R 1.355   |
|              |              | **16** ← use | R 1.52     | R 1.245   | **R 1.5** |
|              |              | 18           | R 1.435    | R 1.18    | R 1.615   |
|              |              | 20           | R 1.355    | R 1.12    | R 1.755   |
| **P720**     | 71.4°        | **12** ← use | R 1.905    | R 1.54    | **R 1.5** |
|              |              | 14           | R 1.8      | R 1.46    | R 1.615   |
|              |              | 16           | R 1.7      | R 1.385   | R 1.755   |

P720 needs less tilt because its field is 8° narrower, so the feet run out of frame sooner — and the
feet are what the rule pins. P720 cannot reach the R 1.35 inner circle at any tilt: head clipping
inside about R 1.55 is expected there, not a fault. Beyond 16° at P800 each extra degree costs more
feet than it gains reach.

The table is on-axis, and the reach falls toward the seams. The sensor's top edge lifts by less than
the tilt off axis, so what a camera sees at tilt 16 (P800, the four units' mean lens) by bearing:

| bearing off the camera axis | top   | bottom | hands from | head from | feet from |
|-----------------------------|-------|--------|------------|-----------|-----------|
| 0° (axis)                   | 56.3° | −24.3° | R 1.5      | R 1.25    | R 1.45    |
| 30°                         | 53.8° | −24.6° | R 1.6      | R 1.3     | R 1.45    |
| 45° (seam)                  | 50.5° | −24.9° | R 1.75     | R 1.45    | R 1.45    |
| 63.5° (frame edge)          | 44.1° | −25.3° | R 2.1      | R 1.7     | R 1.4     |

The feet rule holds all round; the overhead reach is a four-leaf pattern, R 1.5 on the axes and R 1.75
at the seams. That is the mount, the same in any projection or frame height: a shorter frame can only
equalise it by cutting the middle. The frame delivers all of it at the full-reach height (1152
rows at P800 and tilt 16); at the sensor's own 800 rows the tangent rows would cap the top at 43.7°
everywhere — hands from R 2.1, head from R 1.7 — which is why the frame is taller than the sensor.

The panel shows this live, for the configuration actually running. The tables above are the design
reference; `tracker.rig` is the check. After `hfov`, `vfov`, `view_tilt` and the frame's two edge angles it
publishes, as radii from the fixture:

| read-out     | what it is                                                              |
|--------------|-------------------------------------------------------------------------|
| `feet_from`  | nearest radius with the feet in frame — compare with `zone_min_radius`  |
| `hands_from` | nearest radius with 2.2 m raised hands in frame, on a camera's axis     |
| `hands_seam` | the same along a seam line, the worse of its two sides                  |

All three are measured against what the sensor fills per column (`frame_coverage`), not the frame's
rows, so the black arch counts. At the derived height the top is the sensor's own edge, falling
toward the seams, so the seam read-out is the worse of the two hands read-outs. The studio settings file
(P720, tilt 15, the derived 960 rows): feet from R 1.72, hands from R 1.67 on the axis and R 2.0 on
the seam. The seam line is
searched, not read off the 45° column: a person on it near the fixture is seen by the camera ≈9°
wider than the seam's own bearing, because the camera sits 0.36 m out.

Three facts about what `view_tilt` moves. `angle_bottom` follows it 1:1: the frame is pinned at the
sensor's lowest reach, a lens constant below the tilt. `angle_top` follows it too, since the derived
height ends the frame at the sensor's top on the center column. The row scale is `fov` and the
frame's shape; tilt reaches it through the derived height.

### What the horizontal field allows

The vertical field decides whether a person fits; the horizontal field — `fov`, identical at P720 and
P800 — decides whether they are inside any camera's sector at all. It binds at the seams, where a
person is 45° off both neighbouring axes. Because each camera sits 0.36 m out from the center, its
127° covers less of the room as measured from the center, worst up close:

| R      | one camera's azimuth span | overlap at each seam                  |
|--------|---------------------------|---------------------------------------|
| 1.0 m  | 89.4°                     | −0.6° — the sectors do not meet       |
| 1.35 m | 99.4°                     | +9.4°                                 |
| 1.5 m  | 102.2°                    | +12.2°                                |
| 2.1 m  | 109.3°                    | +19.3° — the focus and parallax depth |
| 3.5 m  | 116.4°                    | +26.4°                                |

- **R 1.015 m** — a seam person's center enters one camera. Below it they are in the gap and
  invisible, which is why R 1 m is the hard floor: a consequence of the camera radius, not a choice.
- **R 1.765 m** — a whole body (50 cm shoulders) fits inside one camera. Between the two, a seam person
  is cut on one side in each camera and the box center leans toward the visible side, ≈3° at R 1.35 m
  — a wobble at the handover, not a failure.

On a camera's own axis the horizontal field never binds (a whole body fits from R 0.485 m), so these
are seam properties only.

### Reading the panorama

The second row is the whole rig as one 360° strip: azimuth 0 at the left edge, linear in degrees,
elevation up the side, both measured at the rig center. The rows are the tangent of elevation, as the
camera frames' are, so a person or a ceiling edge has the same shape in the strip as in the frames
above it, and the only difference between the two is the azimuth re-projection to the rig center. A
degree at the horizon is the same size either way; the grid's elevation lines spread toward the top.
(The strip is stitched from the frames through the tracker's published row model; `strip.strip_y`
owns the strip's own rows.) The four images are drawn on top of each other at the azimuth each camera
claims, and the tracker's own view of the same people is drawn over them on the same vertical scale:
image right and marks wrong means the distance model, not the camera. The marks are the unfused
observations, one per camera that sees a player, not the fused tracklets the installation reads: the fusion
hides camera error, while a player on a seam has two observations whose world angles disagree when
the geometry is wrong.

`render.panorama.parts` is a checklist of the pieces, each independent:

| part     | what it draws                                                                  |
|----------|--------------------------------------------------------------------------------|
| `image`  | the four camera frames, stitched                                               |
| `seams`  | the dead zone (red bands), the seam rule defined on a camera's own frame       |
| `grid`   | every reference line in the strip's two axes, the degree labels and the footer |
| `marks`  | a mark per observation, and a grey line per detection a filter rejected        |
| `labels` | each mark's label: `#player cam az R distance H height`, or a rejection        |

The grid's lines are the degree lattice, the sector boundaries (orange), the camera axes (blue), the
overlap (yellow verticals), the green horizon and the yellow zone band. A mark is a line with a foot
tick at the reported distance, inside a field as wide as the rule that governs it.

**A mark is the tracker's view, not the picture, and its two axes use two depths.** Its x is that
camera's own world azimuth (`world_angle`), at `rig.parallax_radius`, never at a person's measured
distance; its field follows x onto that cylinder. What the tracker emits for a person seen by two
cameras is a blend of their views, which lies between their two lines; the installation's azimuth is drawn by
the azimuth overlay. A mark's rows go through the person's own distance instead, which is what makes
the foot tick exact against the zone band (*Two axes, and the depth that varies*). The image is
stitched at `focus_radius`, set to the same R 2.1, so a line sits on its own pixels.

The strip asks four questions, and reading them in order says which number to reach for:

| what you read                                                   | what it tests                                                |
|-----------------------------------------------------------------|--------------------------------------------------------------|
| the two pictures coincide in an overlap                         | the lens and the mount: each unit's calibration, `fov`, the IMU's reading |
| on taped R 1.5 and R 3.5, the foot tick lands on that zone edge | the distance chain: `camera_height`, the zone, `foot_offset` |
| the gap between two lines of one color at a seam                | how far that person is from R 2.1                            |
| whether two fields of one color overlap                         | the linking rules (*Reading the fields*)                     |

The foot tick is the only metres on the strip, and exact (*Calibrating the metres*). The gap is a
depth indicator, not an error: zero on the R 2.1 cylinder, up to 6.7° at the zone's edges
(`modules/tracker/TRACKER.md`, *Why the azimuth does not use the measured distance*). A gap larger than that is the
azimuth chain: `fov`, the IMU's tilt, `camera_radius`.

A line, not a box: the box's width says nothing its azimuth does not. Its bottom end carries the foot
tick, which is the picture of the `R` beside it and the one thing on the strip that can be checked
against a tape to the pixel. `H` is that person's height in metres (`modules/tracker/TRACKER.md`, *The tracker's
height*), and it is the one number on the strip that checks itself: a seam's two observations are at
different distances and so have different box heights in pixels, but their `H` must agree — it is
also what `seam.link_height` compares. Two labels of one color showing different `H` means the
distance model, the levelling or a camera's roll, before any of it reaches the azimuth. The primary
view is opaque and 2 px; a passive view — another camera's view of the same person — is slightly
dimmer and 1 px, its field only outlined, so at a seam the passive field's edges show inside or beyond
the primary's fill. A label's height on the strip is a lane picked by its player slot — the same
index its color comes from, on the strip and in the pose row alike — so labels never collide and
never move as people do, and its x always sits on its own line. A person's two observations at a seam share a
lane: the left one's text runs left and the right one's runs right, so neither crosses the other's line. A person tracked but waiting for a
free player slot is drawn in white with no lane, labelled `#- … waiting` at the top of their line.

**Nobody leaves the strip without a reason.**

- A line fading to grey, its field fading out, is an identity the tracker holds but no longer counts —
  a LOST observation: the device missed them, or a filter stopped counting them (the label then ends
  in the rejection, `past R3.5` or `small`). How far it has faded says how close it is to being
  forgotten: their pose loses its points after `box_predictor.max_age`, and leaves the state machine
  with the identity at `lost_timeout`, the moment the line is fully grey and the field gone.
- A white line with its field is a person tracked while every player slot is in use, labelled
  `waiting` at its top: they enter the state machine when a slot frees, oldest waiter first (`max_players`;
  `modules/tracker/TRACKER.md`, *Observations and worlds*).
- A grey line with no field is a detection the tracker rejected, labelled with the rejection at its
  top:

| label       | rejected because                               | the setting                                             |
|-------------|------------------------------------------------|---------------------------------------------------------|
| `young`     | the device has not held the track long enough  | `tracker.age_filter`                                    |
| `small`     | the box is shorter than the minimum            | `tracker.height_filter`                                 |
| `dead zone` | a new person arriving at a camera's field edge | `tracker.seam.dead_zone`                                |
| `past R3.5` | standing past the far edge                     | `tracker.zone_filter`, at `tracker.rig.zone_max_radius` |

So a person walking out keeps their own mark, fading, and when it has gone grey a grey line labelled
`past R3.5` takes its place for as long as the camera still sees them.

| what you see                                              | what is wrong                                                |
|-----------------------------------------------------------|--------------------------------------------------------------|
| the overlap coincides                                     | nothing                                                      |
| aligns at head height but not at knee height              | the mount — the IMU's tilt or roll; see *The mount readout*  |
| a constant sideways offset across the whole overlap       | a unit's lens (its calibration), not `fov`, the frame's span |
| a residual on one camera's seams only                     | that unit's lens (the `lens:` line of the open log)          |
| a residual growing toward the frame edges on every camera | the lens is not equidistant — re-read the calibrations       |
| two lines of one color on a seam, opening and closing     | nothing — the depth indicator, 0 at R 2.1, 6.7° at the edges |
| two lines of one color further apart than 6.7°, anywhere  | the azimuth chain — `fov`, the IMU's tilt, `camera_radius`   |
| every line sits beside its own pixels                     | `focus_radius` differs from `tracker.rig.parallax_radius`    |
| the strong line flips between two cameras at a seam       | `tracker.seam.hysteresis`, `tracker.seam.hold`               |

The image is stitched for one assumed depth, `render.panorama.focus_radius`, R 2.1 — the tracker's
parallax depth, so marks and pixels agree. It is exact there and ghosts by a bounded amount elsewhere
(+3.3° at R 1.5, −3.0° at R 3.5, per camera), so judge alignment with someone near the middle of the
room. Nothing about a person feeds the image or the marks' x, so nothing about a person can fool
either. `focus_radius` is a render setting and does not follow the zone: after changing the zone, set
it to the new `tracker.rig.parallax_radius`.

### Two axes, and the depth that varies

There is one space, with two axes, and everything on the strip uses them: x is azimuth at the rig
center, y is elevation at the rig center (`strip_y`). There is no image space — the stitch starts from
a strip column, turns it into (azimuth, elevation), and works backwards into each camera's frame,
which is what makes drawing data over pixels meaningful. Two things opt out of one axis each and
neither is a measurement: the dead zone uses x only and runs the full height, and a label's y is a
lane picked by the player slot.

What varies is the depth assumed to get into that space. Both axes need an assumed distance to turn a
camera's view into the center's, and each thing drawn names its own:

| drawn thing                            | x              | y                | depth                                          |
|----------------------------------------|----------------|------------------|------------------------------------------------|
| image (`image`)                        | center azimuth | center elevation | `focus_radius`                                 |
| dead zone (`seams`)                    | center azimuth | full height      | `focus_radius`                                 |
| lattice, seam and axis lines (`grid`)  | center azimuth | —                | exact                                          |
| overlap verticals (`grid`)             | center azimuth | —                | `parallax_radius`                              |
| horizon, zone band (`grid`)            | —              | center elevation | exact                                          |
| mark: line, foot tick, field (`marks`) | center azimuth | center elevation | x: `parallax_radius`, y: the person's distance |
| label (`labels`)                       | center azimuth | lane by player   | `parallax_radius`                              |

**The rule: two things on the strip are comparable only if they share an axis and a depth.** A
misalignment on this display is a pair that shares the axis and not the depth — an overlap line off
where a mark's field actually switches, marks beside their own pixels, a foot tick off its own zone
edge. In the code the depth parameter of the shared functions is called `depth_radius`, after no one
caller's depth; `elevation_window` is the exception, because it is the strip's single y scale and
moves everything on it together.

Exact means no depth enters at all — a seam is a bearing, and a floor circle's depression is
`atan(camera_height / R)` whatever anything assumes — so those are the things a tape can check. Two
lines cross the boundary. The dead zone agrees with the picture at every depth, because the rule reads
the raw image column and the stitch places the picture through the same map. The foot tick is exact
against the zone band, because going through the person's own distance makes the lens height cancel:
`atan(tan(−atan(h/d))·d/R) = atan(−h/R)`, the zone band's own formula.

- **The overlap**, `rig.overlap` wide (31.0° on this rig), symmetric about each seam. Nothing tunable,
  and it marks one thing: where a mark's field changes width, from `seam.link_angle` inside to
  `reacquire_angle` outside. It is `angle_in_overlap`'s own threshold — a local angle of 28.3°,
  derived at the zone's far edge so the flag never under-reports (`modules/tracker/TRACKER.md`, *Linking on a seam*)
  — projected at `rig.parallax_radius`, the depth the marks are drawn at. A local angle has no single
  azimuth, and the same threshold drawn at the far edge instead would land 2.3° away,
  where nothing happens. It is not where the two pictures meet, which is 19.3° at R 2.1 and which the
  frames show for themselves: the flag is generous, so the yellow lines sit outside the visible
  overlap. It goes to zero below about R 1, where the sectors stop meeting (*What the horizontal field
  allows*), and the lines then vanish.
- **The zone band**, the tracked floor: a translucent band between `rig.zone_min_radius` and
  `rig.zone_max_radius`, at the depressions they subtend at the rig center, `atan(camera_height / R)`
  — R 1.5 is −18.4° and R 3.5 is −8.1°. A floor circle of constant radius is a constant depression,
  so the zone is a band of rows, the same at every azimuth. Tape the two circles on the floor and they
  must land on the band's two edges. It is also what a person's mark is read against: a mark's line
  ends at the foot row, so someone inside the zone has that end inside the band. The band is clipped
  to the strip's window, and at the studio settings file it runs off the bottom: the window bottom is −16.9°
  against R 1.5's −18.4° (the strip shows less than the frames do: `elevation_window` takes the band at
  its tightest column so no column fades to black). A fill that runs off the edge says *continues past
  here*, which a line pinned to the boundary row could not.
- **The dead zone**, `seam.dead_zone` in from each camera's own field edges, where that camera refuses
  to start a new person. It is a band in image space because the rule reads the raw local angle — the
  image column — and the stitch places the picture through the same map, so band and pixels agree at
  every depth, and it can be checked against the image anywhere. A person is born as long as one
  camera accepts them, so the region where nobody can be born is where two red bands overlap: at
  R 1.35 they do, on the seam; from about R 1.5 they no longer do.

The link rule is not a zone — it is a property of a pair of observations, not of a place — so it is
drawn as a field around each mark instead (*Reading the fields*).

`render.panorama.blend` sets how the overlap combines. `MAX` is the default and what the rest of this
procedure assumes; the others are second opinions on the same seam:

| mode          | read it for                                                       |
|---------------|-------------------------------------------------------------------|
| `MAX` / `MIN` | the plain picture; a ghost as a doubled bright (or dark) edge     |
| `AVERAGE`     | a ghost as a soft double image                                    |
| `DIFFERENCE`  | tune for black, the most sensitive; read the edges, not the level |
| `SPLIT`       | which way it is wrong — one camera red, the other green           |
| `STRIPE`      | alternating columns, so a straight edge zigzags                   |

`MAX` and `AVERAGE` merge the two views; the others compare them, and outside an overlap, where there is only one
view, they show the plain picture, except `DIFFERENCE`, which goes black there so only the overlaps light up.
`MIN` shows the dark double edge on bright content. Each camera runs its own auto-exposure, so in
`DIFFERENCE` a brightness mismatch lifts the whole band off black. In `SPLIT` the leading fringe is the
left camera. `STRIPE` is blind to exposure differences, so it is the mode for two cameras that disagree
on brightness.

**A free check of the whole azimuth chain:** at R 2.1 each camera spans 109.3° of the strip, not 127°.
Set `tracker.rig.camera_radius` to 0 and every image snaps to exactly 127° with 37° overlaps. It is a
live slider, so this exercises the entire geometry in two drags.

### Reading the fields

Each observation's line sits inside a translucent field of its own color, the same height as the
line, as wide as the rule that decides what that observation may be joined to: `seam.link_angle`
where a second camera also sees it, `reacquire_angle` where none does. So the width says which rule
owns that part of the turn, and walking one person from mid-field to a seam visibly widens their field
as the second camera picks them up. The rules themselves are in `modules/tracker/TRACKER.md`, *Observations and worlds* and
*Linking on a seam*.

**Read it as a pair test.** The field is the rule's angle wide rather than that much either side of
the line: both gates have the form `|Δ| ≤ angle`, so two fields each `angle` wide touch at exactly the
difference the gate allows. Two fields of one color that overlap are two observations the tracker
will join; two colors that overlap are two people it might confuse. Fields of ±`angle` would overlap
out to twice the gate and claim links that never happen — at `link_angle` 15 they would show a link
for two views 30° apart. `modules/render/modules/tracker/panoramic/tests/test_marks.py` asserts that drawn overlap and
`Seams._observations_match` agree case for case.

Two things the field does not say:

- Both rules apply inside an overlap — a re-acquisition is tried first, everywhere — but the
  cross-camera one is the one tuned there, so it is the one drawn there.
- The re-acquire rule is in a camera's local angle, and the strip is in azimuth, so that field converts
  through the person's own distance and measures less than `reacquire_angle` against the degree grid:
  `d / (d + r)` of it on axis, so 5° reads as 4.5° at 3 m and 4.7° at 6 m. The same conversion is
  applied to the positions, which keeps the pair test valid once drawn.

The footer prints all of it — `dead 6.5°  link 15.0°/0.20  reacquire 7.0°` on the studio settings file — so a
width on screen can be checked against the number that produced it.

**Setting the seam values.** One person crossing a seam keeps two overlapping fields of one color with
their arms down; two people a metre apart do not overlap at all. What `link_angle` has to cover —
the body and the parallax residual — is tabled in `TRACKING.md`, *Seam settings*.

### The horizon check

The green line is elevation 0: the level plane at lens height, 0.50 m. Anything at that height lands
on it at any distance — the parallax correction scales elevations, and zero stays zero — so it is the
one row in the panorama that is exact everywhere, not only at the focus radius. It is also the zero the
tracker measures distance from (`modules/tracker/TRACKER.md`, *The tracker's distance*).

Tape at 50 cm on the wall in front of each camera and read it against the line:

| the tape                                        | what is wrong                                       |
|-------------------------------------------------|-----------------------------------------------------|
| on the line, all the way round                  | nothing                                             |
| below the line in every camera                  | the warp undoes less tilt than the cameras have     |
| above the line in every camera                  | the warp undoes more tilt than the cameras have     |
| slants across one camera's image                | that camera's roll reading is off: `imu.zero_roll`  |
| on the line in one camera, off in its neighbour | those two disagree; that seam ghosts vertically     |

Without tape: a standing person's knees are at about lens height. Standing still at a few distances
along one camera's axis, a gap that stays constant is the levelling error; a gap that grows as they
come closer is only their knee not being at 50 cm (5 cm is ≈3° at 1 m, ≈0.6° at 5 m). Judge standing
still — a stride moves the knee.

### The mount readout

Each camera's warp undoes the tilt and roll its own IMU read when Straighten was pressed
(`modules/camera/CAMERA.md`, *The OAK-D*): the mesh is fixed when the device opens. `camera.straighten`
presses every camera's; `camera.cam_N.straighten` one camera's, which reopens while the others run on. The
reading is `camera.cam_N.tilt_calibrated` and `roll_calibrated`, kept when the settings file is saved. A
camera never straightened warps at tilt 0 and roll 0. Straighten does nothing in simulation.

- **`camera.cam_N.imu.tilt_measured` / `roll_measured`** — from each board's IMU, live.
- **`camera.camera_health.health`** — pinned, always on screen: the worst camera's verdict. A camera is green when
  its video keeps its rate and its live tilt and roll are within 0.25° (`TILT_STEP`) of what its warp undoes
  (`camera.cam_N.imu.health`), amber otherwise or on another link than its own, red when it does not run, the log
  naming the camera and why; on the IMU a tripod moved, and Straighten fixes it. A board without an IMU has no IMU
  verdict and never warns; check its roll by eye against a vertical edge.
- **The camera row** — each camera's view carries its video frame rate and its tilt and roll moved since
  the open (live − corrected, signed), each red past 0.25°, with `no IMU` in place of tilt and roll for a
  board without one. It is what names the camera and the axis when the light is off; a frame rate more than 5 % off
  `requested_fps` turns the light amber.
- **`camera.cam_N.imu.zero_tilt` / `zero_roll`** — the IMU's zero offset: what that camera's IMU reads when level. Subtracted from
  the raw reading, so the tilt and roll the warp undoes are the camera's true ones. Per camera and never
  shared: it absorbs each unit's own sensor error, and those differ (cam_2 reads −2.25° roll sitting
  level; see *Site facts*). A wrong roll slants that camera's picture, a wrong tilt moves its horizon;
  `view_tilt` cannot fix one unit, as it is where all cameras look.
- **The open's lens line in the log** — the field this unit's own calibration spans across the
  frame (127.5–129.8° on this rig). A check that the sensor variant is the wide one (not ~97°), never
  alarmed on.

Roll matters more than it looks: it doubles at the seams. Neighbouring cameras see a seam on opposite
sides of their own centers, so the same roll moves the shared content in opposite vertical directions
— ≈2.2° of vertical mismatch per 1.2° of roll. A roll common to all four does not cancel. So a wrong
`imu.zero_roll` shows at the seams first.

### Calibrating the metres

Two stages that fix different things and do not interact: stage 1 removes the drift, stage 2 the
scale. Do them in order, with `image` + `grid` + `marks` + `labels` on the panorama. What the tracker
measures and why `foot_offset` is the correction is in `modules/tracker/TRACKER.md`, *Distance and height*.

**1. Walk one person out and turn `tracker.foot_offset` until `H` stops drifting.** `H` is
distance-invariant by construction, so any drift is the detector's pad and nothing else. On the studio
frame, with the detector's pad at 0.03 of the frame height, a 1.8 m person prints:

| camera distance    | 1.5 m | 2.5 m | 3.8 m |
|--------------------|-------|-------|-------|
| `H`, offset 0      | 1.63  | 1.54  | 1.44  |
| `H`, offset 0.03   | 1.80  | 1.80  | 1.80  |

It is self-signing: falling as they walk away means increase, rising means decrease. The model check is
built in — if `H` is already flat but wrong, the bias is proportional rather than a fixed pad, and this
setting is the wrong shape for it: it would have to be a fraction of box height instead (the signature
table in `modules/tracker/TRACKER.md`, *The box bottom is not the feet*). Read only the flatness at this stage. Too much offset makes people inside the zone read past
the far edge, so tune by flatness and never overshoot.

**2. Then `H`'s absolute value checks `rig.camera_height`.** Once flat, `H` is the person's real reach
in metres and nothing else can be moving it. If a known 1.80 m person reads 1.65, the lens height is
out by the same factor — remeasure it rather than tuning `H` back.

**Confirmation with tape.** Tape the R 1.5 and R 3.5 circles and stand on each: the mark's foot tick
must land on that edge of the yellow zone band, to the pixel (*Two axes, and the depth that varies*).
`R` on the label reads the taped distance at the same time — the same number as `rig.zone_max_radius`
and the footer's `zone`, with nothing to convert — and the azimuth does not move through any of it.

Judge the feet on the panorama, not on the camera row. `PoseBoxDraw` there reads stage frames, whose
`BBox` the crop extractor has overwritten with the crop ROI — zoomed 1.1× and aspect-filled to 3:4 —
so its bottom sits 10–27 px below the tracker's real ROI bottom, by a distance-dependent amount. The
crop box is the right thing to draw for a crop, and the pose skeleton draws the ankles where pixel
truth about the feet is wanted.

---

## Motor and sensor

The sensor pulses once per revolution when the reflective line on the head passes it; the firmware
forwards it as `/WS/sensor/fall` (only while commanded below 200 rpm) and restarts its sample counter on
it. `MotorController` measures phase and rpm from consecutive pulses (`light/motor.py`); the phase is
raw, 0 = the pulse, offset-agnostic by design. Above 200 rpm the sensor is silent: the state machine anchors the
spin-up on that silence (`is_projecting`) and the spin-down on the playhead lock (`is_locked`) — see `STATES.md`.
Where the sensor or the line sit is not a calibration input; the playhead offset absorbs it.

---

## Beam mode

**Role:** the playhead is the content clock in both modes; in beam mode it is also the bar's heading
as an azimuth, because the beams are where the bar points.

**What sets it:** the playhead offset, `light.playhead.pulse_offset`, degrees. The playhead NCO tracks
the measured motor phase while locked and adds it (`light/playhead.py`). (The per-pose feature
`PlayheadOffset` is a different thing in a different namespace.)

**What depends on it:**
- `PlayheadOffset = azimuth − playhead` per pose (`pose/playhead_offset.py`): the flash layers fire on
  it, and the sound receives it (`/pose/N/playhead/offset`).
- The hit that starts INTRO, and whose pose `HitSync` records, is the tick the playhead is closest to the
  person, the same tick the flash lights (`pose/hit.py`, the one `PlayheadCrossing`, stamped on the pose as
  `Hit`). A wrong offset fires the intro early or late.
- The bar simulation on screen draws the four beam lights at this heading.
- Max receives it as `/global/playhead`.

Calibrating it aligns all three consumers at once. The flash lights the `frames` ticks closest to the
person (1 in the settings file), so on a correct offset the single flash sits within half a playhead step
(3.6° at 36 rpm) of them.
Re-tune after changing `light.motor.beam_rpm`: the loop delay inside the offset scales with speed.

Across a spin-up and a spin-down the playhead is never reset; only its rate source changes
(`light/playhead.py`):

- *Spin-up:* it stops tracking the bar and free-runs at `beam_rpm` from wherever it was. The beam at
  azimuth θ becomes the pose instrument's playhead marker at θ (`PlayheadMarker`; alone in the
  `projection_playhead` debug layer), continuing at the same rate. (What the wall
  shows during the acceleration is covered in `STATES.md`.)
- *Spin-down:* the bar lands at an angle unrelated to the content clock. The playhead keeps
  free-running until a current sensor reading sits near `beam_rpm`, then `tracking`
  eases it onto the bar over roughly 1 / `tracking` ticks. Up to half a turn of re-alignment is
  physics, not calibration; the state machine hides it by exiting S9–S11 only once the lock is in.

---

## Projection mode

**Role:** the projection — four strips painting one 3600-pixel image around the room.

**What sets it:**
- The projection offset, `inout.osc_light_sender.projection_offset`, degrees — rotates the whole projection
  as it goes on the wire (`inout/osc_light_sender.py`), so the frame on the board stays azimuth-true.
  It absorbs the reflective line's position and the firmware's quarter turn.
- The interlace, `inout.osc_light_sender.interlace` (see *Interlacing*), ±10 px. The firmware boots
  with its own values (`cor2` 3, `cor1` 1); ours replace them on connect and once a second, so the
  firmware side is never where to tune.
- `light.brightness` and the sender's `curve` / `lower_edge` / `upper_edge` — brightness, not
  position.

**The four beam lights**, relative to the front white in the bar's direction: back white +180°, `blue[0]`
−90°, `blue[R/2]` +90° — what `BEAM_LIGHT_HEADINGS` (`light/frame.py`) encodes. Standing at the
fixture facing along the front beam, `blue[0]` is on the right; the code and the fixture's labels call
it "left" (site fact), reading from the wall looking at the fixture. Which physical strip is wired to
`blue[0]` is a wiring fact to confirm (*Site facts*).

---

## Layers

**Beam layers** write the four beam lights by name — `front_white`, `back_white`, `left_blue`,
`right_blue` on `LightFrame.beam_lights` — and nothing else (`layers/_base_layer.py`, `BeamLayer`). No
calibration of their own: the beam light shines where the bar points, and where that is as an azimuth is the
playhead. The sender copies them into the pixels the firmware reads in beam mode (pixel 0 and 1800 of
each channel, `FIRMWARE_LIGHT_SLOT_AZIMUTHS`), which the projection offset and interlace cannot reach. A
beam layer that reacts to people (`beam_flash`) depends on `PlayheadOffset`.

**Projection layers** draw the projection at normalized azimuths — `pose_instrument` at each player's
`Azimuth` and its playhead marker at the playhead (`ProjectionLayer`). No calibration of their own: they
author in azimuth, and the sender applies the projection offset and interlace on the way out.

---

## Sound (Max)

Max spatialises over the four speakers (site fact). It receives, all azimuths produced here:
`/global/playhead`, `/pose/N/azimuth`, `/pose/N/playhead/offset`, plus the state
(`inout/sound_extras.py`, `modules/inout/osc_sound.py`). With the speakers placed by the layout
there is nothing to tune on the Max side.

Two settings of our own, in `inout.osc_sound_sender`, sent in every bundle:

- **`speaker_offset`** — where speaker 0 stands, as an azimuth (`/global/speaker/offset`, radians on the
  wire). The correction stays on our side so every azimuth Max receives stays true; Max adds this one
  constant in its panner. Placed by the layout it is 0.
- **`volume`** — main volume, 0–1 (`/global/volume`).

Neither is the state machine's state, so neither is zeroed on a blackout: a fader must read true whenever
it is turned, and a calibration must not snap to 0 between runs of the state machine.

**The return path:** `/WS/idle/blue/left` and `/WS/idle/blue/right` → `beam_blue_sound` → the left and right blue
beam lights (named after the fixture's blue-left / blue-right; nothing to do with stereo). No alignment; the
beam lights turn with the bar.

---

## Screen

Two simulations share the `ws_light` row, and the render draws whichever matches the fixture's mode
(`render/render.py`): the beam view in beam mode draws the four beam lights at the playhead heading; the projection
view in projection mode shows the projection as it leaves the compositor. Both are azimuth-true,
because the projection offset is applied in the sender and never touches the frame on the board.

**The check, no hardware needed:** in projection mode the projection view's playhead line must sit under the
beam view's front beam light and the tracker row's person, and a spin-up must not move it. The screen shows
the room's angles; only the wall shows what the fixture makes of them.

---

## Simulation

Nothing here applies to a simulated session, and no separate settings file is needed: the offsets describe
the physical build, and a recording carries its own frame. The installation compares a person's `Azimuth` from
the recording with the playhead from the simulated motor, both in one frame, so the flash, the hit, the
sound and both screen views are self-consistent.

- Existing recordings are 1280 × 720 raw clips, shot at `tilt = 0`. Set `resolution` to P720 in the
  playback settings file and the whole chain derives correctly — the frame height, the window and the horizon
  row, the distance estimate and the panorama's geometry. Left at P800 the warp expects an 800-row clip
  and every frame-relative number is off (the simulator warns once).
- A chunk recorded raw (`straightened` False in its info) is warped at the tilt and roll its first
  frame recorded, at `view_tilt` and roll 0 where it has none, so old footage can carry a horizon error.

---

## Open

- **The zone's two radii are declared, not measured.** `rig.zone_min_radius` / `zone_max_radius`
  (R 1.5 – R 3.5) decide the overlap band, the parallax depth and the far edge, so they are
  load-bearing. Tape both circles on the floor and check them against the yellow zone band's edges;
  the near one is below what the strip can show at P720 / `view_tilt` 15, so the band runs off the bottom
  there and R 1.5 has to be judged in the camera frames instead. If the room's usable area is
  different, change these rather than anything derived from them.
- **The panorama counts the black arch as covered.** The stitch culls by the frame's window (the center
  column's reach), not per column, so in the top corners of a camera's field the comparing blends
  (`AVERAGE`, `DIFFERENCE`, `SPLIT`, `STRIPE`) mix black into the count. `MAX`, the mode the procedure
  uses, is unaffected: black loses to the neighbour. Exact culling would take a per-column coverage
  texture per camera from `frame_coverage`, published by each `Camera`.
- **A virtual camera per person for the pose** (maybe): the cylindrical crop is a level pinhole panned
  to the person; re-projecting the crop as a pinhole pitched at the person would be the most typical
  photograph the pose model could get. A per-crop warp in the crop extractor, no change to the shared
  frame. Worth an A/B on keypoint confidence at raised arms and close range.
- **A placement aid** (maybe): since placement is the room-side calibration, projection layers that put
  the sector boundaries and centers on the wall would make it easier. The IMU cannot help with azimuth
  — its magnetometer is useless next to the motor and the LED strips.

The tracker's known limits are in `modules/tracker/TRACKER.md`, *Known limits*.

---

## Site facts

`R` is a radius from the fixture axis, because that is where everything here is built and taped from,
and it is what the settings, the panorama's footer and a mark's `R` all carry — one number, no halving.
The only `Ø` in this document is the `fixture:` line's own hardware: a ring or a tube is described by
its cross-section, as its supplier does, and converting those to radii would make the document harder
to check against the parts.

    reference:        the connection side of the cube                            (site fact)
    direction:        counter-clockwise seen from above                          (site fact)
    azimuth 0:        the center of the connection side                          (rule — follows from the cameras)
    cameras:          on the corners, 15 cm beyond the cube, pointing diagonally;
                      camera 0 at the corner counter-clockwise of the connection
                      side, then counter-clockwise; camera R 0.36, height 0.50 m  (rule; taped)
    speakers:         parallel to the faces, 10 cm off, pointing out; speaker 0
                      on the connection side, then counter-clockwise             (rule)
    play zone:        R 1.35 m to R 3.5 m; hard floor R 1 m                        (site decision)
    tracked zone:     R 1.5 – R 3.5 = rig.zone_*; drives the overlap band, the
                      parallax depth and the far edge. Three notions in this doc:
                      the play zone (R 1.35 – R 3.5), the hard floor (R 1) and
                      this, the calibrated span the code acts on               (site decision)
    panorama focus:   R 2.1 = rig.parallax_radius, the zone's harmonic mean      (derived)
    seam overlap:     the flag is 28.3° of local angle, taken at the zone's far
                      edge; drawn as 31.0° of azimuth at the parallax depth,
                      where a mark's field switches. The two cameras' pictures
                      share 19.3° at R 2.1, 9.4° at R 1.35, none by R 1          (derived)
    foot_offset:      0.03 of frame height, ≈29 px on 960 rows                   (walked out on the rig)
    room:             8 × 8 m, machine in the middle                              (site fact)
    fixture:          cube 25 × 25 × 28 cm; rings Ø 25 / Ø 20 × 3.5 cm; tube Ø 20 × 154 cm;
                      head 9 × 9 cm; light from ≈ 32 cm                          (site fact)
    speakers:         25 × 25 × 33 cm, centers 35 cm from the axis                (site fact)
    camera:           OAK-D Pro W left mono, 127° × 79.5°; 10 × 3.5 × 3.5 cm body on a
                      50 cm tripod; IR filter, does not see the light             (spec / site fact)
    lens, per unit:   its factory calibration, read at open; the table under The lens (read 2026-09-12)
    frame height:     frame_height 1152 at P800 / view_tilt 16 (the open log names it)
    drawing:          "White Space Layout Sheet.pdf", two A3 pages, to scale
    blue[0]:          wired to the strip labelled "blue left" / "blue right"     (confirm)
    LED strips:       the two arms' LEDs are mounted out of phase and interlace   (site fact)

    playhead offset:    262.8°                                   (tuned — re-check with the flash)
    projection offset:  198.0°                                   (tuned — re-check with the projected line)
    front beam light at pulse: θ = 252°                          (derived from the two)
    loop delay, beam:   ≈ 50 ms (42–58) at 36 rpm                (derived — the 10.8° residual)
    interlace:          white_1 +5, blue_0 −10, blue_1 +9 px     (tuned)
    resolution / tilt:  target P800, view_tilt 16°               (the table under Camera; next recording)
                        a settings file's P720 / view_tilt 15 is for playing back the old 720-row footage,
                        whose capture tilt is unknown; the frame height follows either
    tilt, measured:     reads as configured on all four          (IMU)
    roll offsets:       cam_0 −1.00, cam_1 −0.91,
                        cam_2 −2.25, cam_3 −0.70                 (against a level; cam_2 is a sensor error)
