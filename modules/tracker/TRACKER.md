# Tracker

How the cameras' detections become players: the two tiers, the per-camera tracker and the panoramic tracker,
which perception turns into the pose pipeline's frames ([PERCEPTION.md](../perception/PERCEPTION.md#the-perception-stage)). The code-side rules
are in `.claude/rules/tracking.md` and `.claude/rules/tracker-panoramic.md`.

- Everything here is code-verified unless marked **(site fact)** or **(deduction)**.
- Numbers name their configuration. "The White Space rig" is 4 cameras at `camera_radius` 0.36 m and 0.50 m
  high, `fov` 127, the tracked zone R 1.5 – R 3.5; White Space's own values are in
  [TRACKING.md](../../apps/white_space/docs/TRACKING.md).
- Every length is a radius from the fixture axis, the physical center the installation is taped from.

| app         | tracker                                          | players                            |
|-------------|--------------------------------------------------|------------------------------------|
| hd_trio     | `PerCamTracker`                                  | one per camera                     |
| deep_flow   | the camera's own                                 | one per camera                     |
| low_flow    | `PerCamTracker`, or the camera's own at `CAMERA` | up to `max_players` per camera     |
| white_space | `PanoramicTracker`                               | up to `max_players` across the rig |

---

## Two tiers

1. On each camera, YOLO feeds depthai's `ObjectTracker` (`modules/camera/oakd/pipeline.py`, `TRACKER_TYPE` in
   `models.py`). It detects players, associates them frame to frame, bridges short misses as LOST under the same
   id, and hands out device ids. It does not always de-duplicate: NMS can pass two boxes on one body, and a
   dropped player returns under a new id.
2. On the host, a tracker (`modules/tracker/`) works on those device tracks. It adds what one camera cannot
   know, and the same-camera identity the device fails to settle.

With the PC detector (low_flow on `device` `PC`, live and in playback), the first tier runs on the host instead:
perception's person detector and the OC-SORT tracker ([below](#the-oc-sort-tracker)) stand in for the camera's YOLO
and `ObjectTracker`, the camera runs no model pipeline, and their tracklets are the only ones. Every other app takes the
camera's: the device's YOLO live and the recorded tracklets in playback. The PC detector costs GPU time per image per
camera, not measured live.

Both host trackers run one thread. A camera's message is queued (`submit_cam_tracklets`); the tracklet bang (`update`) wakes it for a tick at the time of the message that triggered
it. A tick takes the queued messages through the intake, expires (the per-camera tracker expires per message instead), and
emits a `TrackletDict` keyed by player slot.
`Tracklet` (`modules/camera`'s contract, as a camera that picks its players hands them on the same message) has the slot as `track_id`. A `Tracklet` is generic over its annotation: `Tracklet[None]` as the camera
reports it and in the per-camera tracker, `Tracklet[PanoramicAnnotation]` in the panoramic store and on its
channels; perception takes either, reading only the `TrackerAnnotation` protocol.

## The per-camera tracker

`PerCamTracker` (`per_cam_tracker.py`) holds up to `max_players` players per camera, each on a slot of its own: the
slots of a camera follow those of the camera before, so with one player a slot is its camera's id. The app passes
`num_cams` and `max_players`. Which tracks are the players is the picker's, a plain function without state
(`pick_players` in `player_picker.py`). Each camera message is handled whole, slot by slot, then expires the camera's
players at the message's time, and goes on at once (`add_cam_tracklets_callback`) as a camera that picks its players
hands it on: its tracklets named with their player's slot (`track_id`, None for nobody's) and the camera's players, a
REMOVED one once. hd_trio records it as the camera's truth. A message without tracks is handled too, so a camera that
sees nobody expires its player; a camera that sends no messages keeps it **(deduction)**:

| the message                                        | result                                               |
|----------------------------------------------------|------------------------------------------------------|
| holds the slot's player, REMOVED                   | the player is removed after this tick                |
| holds the player, LOST or outside the stay area    | the player goes LOST, box and `last_active` kept     |
| holds the player                                   | the player's box is refreshed, `created_at` kept     |
| the slot was free, a track is in the enter area    | the oldest such track (`device_age`) takes the slot  |

The enter area is `enter.center`, `enter.height` and `enter.bottom`, with `enter.delay`, timed by stamps: a track enters
that long after the frame it first appeared in (`first_stamps`, gone once a message says it REMOVED or holds it no more), so a skipped detector run
does not shift it. The stay area is the looser `stay.center` and `stay.height`, so a player moving off center or
crouching stays. Of two tracks equally old the one nearest the area's center is first, then the lowest device id. A
player not detected for `stay.timeout` is removed, which in deep_flow and low_flow also ends their pose, as perception
has no timeout of its own there. Its range ends at `LOST_TIME`, as the device's or the OC-SORT tracker's REMOVED ends a
player whatever it says. A person past `max_players` is ignored until a slot is free.

Each device runs one tracker. Where the OAK4 picks its players, before its crops ([OAK4.md](../camera/oak4/OAK4.md#pose-pipelines)),
its own tracking is the only tracker: the camera hands on its players itself, and the PC runs none. That is deep_flow,
and low_flow on `device` `CAMERA`; their replays hand on the recorded players
([RECORDING.md](../recording/RECORDING.md#the-replay-camera)). low_flow on `PC` runs this tracker. The camera's picker
follows this one's rule, as its own copy.

## The OC-SORT tracker

`OcSortTracker` (`oc_sort_tracker.py`) stands in for the camera's `ObjectTracker` where the detector runs on the host:
one per camera, fed the person detector's detections, the last model of perception
([PERCEPTION.md](../perception/PERCEPTION.md#the-perception-stage)). It is the OAK4's algorithm: OC-SORT, by its authors'
Python (noahcao/OC_SORT), with the parameters and the track's life of depthai-core 3.12.2 (`OCSTracker`,
`src/utility/ObjectTrackerImpl.cpp`); the notices are in `LICENSE_OC_SORT`. It is checked run by run against depthai's
own tracker on the host (`test_oc_sort_reference.py`). Whether the firmware runs the same source is not measured
**(deduction)**.

A run's boxes are matched to the tracks in two rounds, a track hands on the box it was matched with, and a LOST one its
last:

- Round 1: the overlap (IoU) of each box with the box each track's filter predicts (`OcSortFilter`), plus the momentum
  (OCM): how well the way from the track's last box to this one continues the way to its last box, weighted by the box's
  score and `INERTIA`.
- Round 2, for what round 1 leaves (OCR): the overlap with the track's last box. LOST tracks take part as well, and a
  NEW one without a match has none.
- A pair overlapping less than `IOU_THRESHOLD` is never matched, and one that costs more than `COST_LIMIT` is left.
- After a loss the filter goes back to the state it had and is walked in a straight line from the last box to the new
  one (the re-update, ORU).

| constant          | value     | depthai's                                                       | what it is                           |
|-------------------|-----------|-----------------------------------------------------------------|--------------------------------------|
| `IOU_THRESHOLD`   | 0.2       | `occlusionRatioThreshold`, its default                          | the least overlap of a match         |
| `BIRTH_THRESHOLD` | 3         | `trackletBirthThreshold`, its default                           | the match that makes a track TRACKED |
| `INERTIA`         | 0.3941737 | fixed in `OCSTracker::init`                                     | the weight of the momentum           |
| `COST_LIMIT`      | 0.01      | fixed, `execLapjv`                                              | the cost a pair is left at           |
| `FRAME`           | 640 x 512 | the frame the OAK4's tracker sees, the network's **(deduction)** | the pixels the filter counts in      |
| `LOST_TIME`       | 2 s       | `trackletMaxLifespan`, at the camera's own `LOST_TIME`, equal   | how long a track is LOST             |

Constants not listed are the algorithm's own (the filter's noise) or have no effect here: depthai's `trackerThreshold`
(0), its maximum of 60 objects, and its BYTE round, which its detection threshold of 0 leaves without boxes.

- A track is NEW until its third match and REMOVED at its first miss before that, then TRACKED, LOST, and REMOVED
  `LOST_TIME` after its last match; a miss of a NEW track starts its `enter.delay` again. A run without boxes, whether the
  detector found no one or its run was dropped (an empty `Detection`), is a miss.
- `age` counts the track's matches, the birth the first, as the device counts them, and stands still while the track is
  LOST, so a host tracker reads it alike.
- Ids are the smallest free ones, as the device's `SMALLEST_ID`; one is free the run after its REMOVED.
- Limits: the filter steps once a detector run and not by capture time, and counts in pixels of one frame size, whatever
  the app's detector; both are the OAK4's. The white_space and hd_trio cameras, the OAK-D, run another tracker
  (`ZERO_TERM_IMAGELESS`) than this one.
- Where depthai's code errs the original stands, so the two can differ after a loss: the re-update steps y the right
  way, and keeps the box a track was found with.
- It runs on the detector's thread with no thread of its own, as it does not block, and hands each run's tracklets
  on stamped with the image's capture time and marked `straightened`. The app hands its host tracker these or the
  camera's tracklets, never both. An update takes about 0.08 ms with one person and 0.15 ms with three, and a return
  after a 2 s loss at 50 runs a second 2 ms, once **(measured on the development PC)**.

---

## The panoramic tracker

`PanoramicTracker` (`panoramic/`) joins the per-camera tracks of a rig sharing a 360° field of view into
players: same-camera continuations at intake (`reacquire_angle`), simultaneous duplicates by the per-tick
collapse (`same_cam_angle`), and views across the seams. Its parts:

| part               | what it does                                                             |
|--------------------|--------------------------------------------------------------------------|
| `Rig`              | the installation, and what a box means in it (`PanoramicAnnotation`)     |
| `RigSync`          | keeps the `Rig` in step with `RigSettings`, publishes the read-outs      |
| `ObservationStore` | the per-camera observations, grouped into worlds                         |
| `PlayerSlots`      | which worlds hold the `max_players` player slots                         |
| `Seams`            | `SeamSettings`: links, splits, collapses, the primary view, the azimuth  |
| `PanoramicTracker` | the thread: the intake, the tick, the two output channels                |

Two output channels: `add_tracklet_callback` delivers one primary per slotted world, LOST only when no camera sees
the player; `add_observation_callback` delivers every observation (its slot as `track_id`, None while waiting)
and every rejected detection, for the panorama.

### Observations and worlds

Each device track becomes an observation with a host-owned `obs_id` that is never reused. An observation is
immutable and always carries its own camera's box and angles. Observations are grouped into worlds, one per
player; a `world_id` is handed out in order and never reused, so identity never runs out.

Which worlds reach the show is the player slots: up to `max_players` concurrent worlds hold a slot
0..`max_players`−1, the `track_id` everything downstream uses. A world gets a slot at birth if one is free and
keeps it for life, LOST included. A freed slot goes to the back of the queue, so it is reused as late as possible
and a new player never inherits a just-departed player's downstream state. A player beyond capacity is tracked,
shown waiting on the panorama, and gets a slot when one frees, the oldest waiter first; merging two worlds keeps a
slot if either held one. The panel's `players` and `waiting` read-outs publish it.

A device id means something only while its device track lives. After REMOVED the device may hand the number to
someone else, so the observation leaves the live index and stays behind as a LOST anchor until `lost_timeout`.
Anchors let a far camera link a player after the near camera gave up on them.

### Intake

Each detection is handled by the first row that applies (`PanoramicTracker._add_tracklet`):

| # | the detection                                              | result                                  |
|---|------------------------------------------------------------|-----------------------------------------|
| 1 | REMOVED                                                    | the observation becomes an anchor       |
| 2 | LOST                                                       | the observation goes LOST, still live   |
| 3 | a filter rejects it (`young`, `small`, past the far edge)  | tracked: LOST; new: not counted         |
| 4 | already tracked                                            | refreshed, anywhere in frame            |
| 5 | same camera, within `reacquire_angle` of a not-active view | joins that view's world                 |
| 6 | within `seam.dead_zone` of the field edge                  | not counted (`dead zone`)               |
| 7 | matching another camera's view (`seam.link_angle`)         | joins that view's world                 |
| 8 | anything else                                              | a new world                             |

- Every detection is annotated first, before any filter: a rejected detection is still drawn on the panorama with
  its reason, and it needs its angles for that. The annotation is pure geometry, so the order decides nothing.
- The filters come before every identity branch, so nobody is born, re-acquired or linked on a box a filter
  rejects. A tracked player a filter stops counting is a missed detection: their pose carries on from the last
  box for `detection_timeout`, then without points until `lost_timeout` ends them, so a jump or a moment of hidden
  feet changes nothing visible; their box keeps following them with its rejection, but `last_active` does not advance, so both timeouts run.
- Re-acquisition is matched on position alone, nearest wins. The device tracker has no appearance model, so a
  player it drops returns under a new id, and whatever made it drop them usually changed their box. An anchor
  this camera has already re-found elsewhere (beyond `same_cam_angle`) is someone else.
- Re-acquisition joins only LOST anchors, never a simultaneous track: the store can be stale after a quiet camera,
  so a second box on one body births a world and the same tick's collapse settles it on fresh boxes.
- The dead zone applies to births only. An existing player is refreshed and re-acquired inside it; starving them
  would freeze their angles and expire them while the camera still sees them.
- The seam link is tried for every arrival. The overlap band is geometry for the panorama, not a gate: the link
  finds no partner outside `seam.link_angle`, and a fast crossing may only be counted past the band while its
  anchor is still within reach.
- A link or collapse skips a world the camera already sees actively. Two active views from one camera are one
  player only through the same-camera collapse (*Each tick*).

### Each tick

`PanoramicTracker._update_and_notify`, after the intake:

1. Observations older than `lost_timeout` are retired.
2. Split (`Seams.split_worlds`). A world's active view more than 1.5 × `seam.link_angle` from every other active
   view, or more than 1.5 × `same_cam_angle` from an active view of its own camera, moves to a world of its own,
   the youngest first.
3. Collapse (`Seams.collapse_worlds`). Two worlds whose views match across cameras as mutual nearest neighbours
   merge, and so do two worlds whose active views in one camera agree within `same_cam_angle` and overlap; the
   older world keeps its id.
4. Primary (`Seams.pick_primary`) and azimuth (`Seams.world_azimuth`) per world, then one tracklet per slotted
   world is emitted, keyed and stamped by its slot. A world retired in step 1 is not emitted.

A seam link can join the wrong pair: two players arrive together and one camera counts the second before the other
camera does. Nothing about the link is wrong when it is made, so it is repaired when the views disagree. The 1.5
margin keeps a pair hovering at the gate from being split and collapsed on alternate ticks. Only active views
count: a LOST anchor left behind by a player walking on is not a disagreement.

The collapse runs every tick on that tick's boxes, so a duplicate is healed in the tick it is born, before
emission. Across cameras only mutual nearest matches merge, so an observation already explained by a partner in
its own world cannot drag a neighbour in, and a LOST observation may anchor a merge but two worlds never merge on
lost data alone. Within one camera two views must also overlap by a quarter of the smaller box: a duplicate box
sits on the body it duplicates, while a neighbour at a similar bearing barely touches it. World ids are handed out
in order, so the lower one is the older within one camera; across cameras the older world is the one with the
earliest observation, the lower world id on a tie. The survivor keeps its own slot when both worlds hold one
(`PlayerSlots.merge`). Every other tie, the primary's included, goes to the lower `obs_id`.

The primary is the view a world is emitted as. It supplies the box (the crop) and the camera:

| situation                           | primary                                                        |
|-------------------------------------|----------------------------------------------------------------|
| no view active                      | the most recently seen view                                    |
| the primary loses the player        | the active view furthest from its field edge, at once          |
| within `seam.hold` of that handover | unchanged                                                      |
| otherwise                           | a view whose edge distance ≥ the primary's ÷ `seam.hysteresis` |

A LOST primary's box stops updating, so the pose would drop a player another camera still sees; that is why it is
replaced at once. That forced handover skips the ratio and often picks the worse-placed view, which the ratio
would hand straight back when the first camera returns; `hold` blocks that, so a one-frame miss costs one camera
switch, not two. Views inside `seam.dead_zone` come last in both cases, so an exit sliver never takes over from a
view firmly in frame that merely missed a frame, and the pose keeps the whole body rather than a clipped edge box.
Such a view is held LOST until a view that carries weight is active again or it is retired.

The azimuth is the circular mean of the world's views, each weighted by its distance from its field edge less
`seam.dead_zone`. A view can only link once it is that far in, so it arrives weighing nothing, and a view walking
out weighs nothing before it is lost: the azimuth moves continuously through appearance, handover and
disappearance. The two views at a seam disagree by the parallax residual in opposite directions, so emitting only
the primary's would step whenever the primary changes camera; the blend lies between them. It is a circular mean,
so views either side of 0° blend across it. LOST views blend too, so a view the dead zone discounts never defines
the azimuth alone: when the deep view misses a frame, the bearing stays where the player was last weighed.

A freed slot is reused last, and a merge keeps a slot if either world held one: a waiting world kept in a merge
takes the dropped world's slot even past an older waiter, so a player already on the channel stays on it through a
split repair.

The tracker filters nothing on freshness; how stale is too stale is each consumer's call (perception's
`detection_timeout`, with `PerceptionSettings`).

---

## The azimuth

### Why the azimuth does not use the measured distance

The cameras sit `camera_radius` out from the center, aimed radially outward. Two neighbours see one player at
different bearings, and turning a camera bearing into a rig-center azimuth takes a distance
(`camera_local_to_azimuth`, `panoramic/projection.py`).

The tracker can measure a player's distance, off their feet on the floor plane, and does not use it here. The
detector's box bottom varies per player, so the reading is noisy, and the two cameras at a seam err in opposite
directions, so the disagreement doubles. Seam disagreement for one player, White Space rig:

| distance the correction uses           | R 1.5 | R 2.25 | R 3.5 | worst |
|----------------------------------------|-------|--------|-------|-------|
| none, no correction at all             | 23.1° | 14.5°  | 9.0°  | 23.1° |
| the measured one, reading ~50% short   | 16.5° | 11.6°  | 7.8°  | 16.5° |
| a fixed assumed depth, R 2.1           | 6.7°  | 1.0°   | 6.0°  | 6.7°  |
| a perfect per-player distance          | 0°    | 0°     | 0°    | 0°    |

A real body's own seam disagreement, one camera on the chest and the other on a shoulder, is 5.9° / 2.3° / 0.85°
at those radii. A fixed depth therefore sits at the irreducible floor, while the measured distance costs about 10°
more. A bias can be calibrated away; the per-player variance of a box bottom cannot.

So the tracker assumes one depth, `rig.parallax_radius`, derived and never set: the tracked zone's harmonic mean,
`2·min·max/(min+max)`. The correction is linear in `1/d`, and its worst case over the zone is smallest at the
midpoint of `1/d` (`Rig._update_parallax_depth`); on the White Space rig the true optimum, R 2.06, would buy a
third of a degree. The overlap band takes the zone's far edge instead (*Linking on a seam*): a flag on whether a
link is attempted must never under-report, while a correction wants its worst case smallest.

The depth in every projection is assumed, never a player's measurement: the stitch assumes `focus_radius`, the
tracker `parallax_radius`, so `projection`'s depth parameter is named after no caller, and two results are
comparable only at the same depth. The tracker's azimuth goes through the stitch's own chain
(`camera_local_to_azimuth`, inverse `azimuth_to_camera_x`, one triangle), so the tracker's azimuths and the
stitch's placement are the same arithmetic; the round-trip tests guard it. Edge, overlap, dead-zone, hysteresis
and re-acquisition tests stay in the camera's own local angle; only the world azimuth is compared between cameras.
What follows from the fixed depth:

- Nothing behavioural is in metres. Every gate is in degrees, a fraction or seconds; the metres that remain
  (`camera_radius`, `camera_height`, the zone) are tape measurements and declarations.
- The box bottom cannot move a bearing; only the reported metres move.
- The bound is the zone's. Outside it the residual keeps growing (White Space rig: 11.7° at R 1.25, 7.1° at R 4,
  10.1° at R 7). Past the far edge `zone_filter` stops counting players; nearer than the zone nothing filters, so a
  near player crossing a seam can split. The zone has to be taped as it is.
- `seam.link_angle` has to cover the residual plus the body (*Linking on a seam*).

`RigSettings` holds the installation in metres: where the lenses are (`camera_`) and where players are tracked
(`zone_`). One number goes unconverted into `Rig`, `projection`, the stitch shader and the panorama's `R` label.
Its read-only fields are published by the tracker, so the panel and the panorama use the numbers it tracks with:
`parallax_radius`, `overlap` in world azimuth as the panorama's grid measures it, the frame's shape, and the reach.

## Linking on a seam

A player on a seam is seen twice. The settings are in degrees of world azimuth, a fraction of a measured height or
seconds, never in metres and never as a fraction of the overlap:

| setting            | unit                          | what it decides                                                 |
|--------------------|-------------------------------|-----------------------------------------------------------------|
| `seam.dead_zone`   | ° from a camera's field edge  | where that camera refuses to start a new player                 |
| `seam.link_angle`  | ° of world azimuth            | how far apart two cameras' views may be and still be one player |
| `seam.link_height` | fraction of the larger height | a veto on that link when the two heights disagree               |
| `seam.hysteresis`  | ratio                         | how sticky the primary is (*Each tick*)                         |
| `seam.hold`        | s                             | how long a forced handover blocks the way back (*Each tick*)    |
| `reacquire_angle`  | ° of local angle, same camera | how far a returning player may be from the one just lost        |
| `same_cam_angle`   | ° of local angle, same camera | how far apart two tracks in one camera may be and be one player |

Azimuth decides because it is the quantity the calibration verifies; the distance estimate is not, and a player
mid-jump sends it far past the zone.

The height gate is a fraction. The height is measured in metres and needs no re-projection, because one camera
sees both feet and head, so two cameras at different distances agree on it while their box heights differ by tens
of percent. `|H_a − H_b| / max(H_a, H_b)` is scale-free, so one value means the same at every distance and after
any change of frame. It is a veto only, skipped whenever either reading is not a measurement
(`height_is_measured`): nobody is harder to re-find than mid-air, so the height never refuses a link the azimuth
supports.

The overlap band, the local angle a neighbour also sees, is derived once at the zone's far edge, where it is
widest, rather than per player (`Rig._update_overlap_band`). On the White Space rig someone truly at R 3.5, 27° in
from their field edge, is inside the R 3.5 band (28.3°); a band computed from a distance reading of R 2.25 would be
22.8°. Too wide costs nothing, too narrow splits a player. The band is a read-out for the panorama, not a gate. The
same threshold is published in world azimuth at `parallax_radius` (`rig.overlap`), the depth the panorama draws its
marks at, so the line sits where a mark's field changes width. The local band is clamped to half the field, so it
cannot become always-true on a rig of more, narrower sectors.

---

## Distance and height

### The tracker's distance

Floor plane, on tangent rows: `camera_height · focal / (foot_px − horizon_px)` (`Rig.estimate_distance`). The
delivered frame is level and cylindrical, because the camera's warp makes it so (`warp_reprojection`): a column is
one azimuth, a row one tangent of elevation. The row model is the frame's own (`frame_window`, derived by
`RigSync._set_frame` from the camera fields the warp uses) and is published under `rig` as the frame's two edge
angles, `angle_bottom` and `angle_top`, from which `projection.row_model` rebuilds it. `angle_top` may sit above
what the sensor fills; `feet_from`, `hands_from` and `hands_seam` measure against what it fills, for the feet and
for the reference reach (`HANDS_HEIGHT`, 2.2 m: a 1.8 m player with arms up), the hands twice because the
sensor's top edge falls toward the seams. They are the numbers a tilt is chosen by.

The row model is the delivered frame's, upright on every camera: a camera hung upside down delivers its straight
image upright, as its rotation turns it in the warp ([CAMERA.md](../camera/CAMERA.md)), so its boxes are read as any.

Nothing about the player enters it: raised arms or bending over change a box's height, not its feet. The tilt is
inside the window, so the horizon is not the center row, and none of it holds on footage that has not been through
the warp. The row model's two angles carry all of it, so the tracker publishes only the angles, readable and in
the panel's units; `projection.row_from_elevation` is transcribed into the stitch shader. The reach read-outs are
judged against the sensor's picture, not the frame's rows, because the sensor fills less than the frame toward
the sides; per column, because a player on a line is seen at the wider camera bearing.

It cannot see nearer than the picture reaches: anyone closer has their feet below the frame, and the reading is
the detector's extrapolated box bottom, a guess, though the formula is continuous across the edge. It is weak at range: an error in the horizon row grows with the square of
the distance. The reading is not clamped, so the far-edge filter, the panorama's `R` and the foot tick read past
the zone; feet at or above the horizon read as infinitely far.

### The far edge

Past `rig.zone_max_radius` the tracker does not count a player while `zone_filter` is on. It is handled as a
missed detection:

| situation                                         | what happens                                           |
|---------------------------------------------------|--------------------------------------------------------|
| someone first seen past the edge                  | never started: not born, re-acquired or linked         |
| a tracked player steps past briefly (jump, feet)  | nothing visible: posed from their last box             |
| a tracked player walks out                        | leaves the show, then is forgotten                     |
| they step back inside before `lost_timeout`       | the same player, the same slot                         |

It tests a radius from the fixture, not a camera distance (`Rig.beyond_zone`): a camera sits `camera_radius`
toward the player and always reads them nearer than their radius, and the radius is what two cameras at a seam
agree on. Far edge only, because near the fixture the feet are often below the frame and a near test would judge
the detector's guesses. No margin: brief errors are the timeouts' job, steady ones are calibration. An
uncalibrated `foot_offset` reads everyone nearer, so the filter fails open; too much reads players inside the zone
past the edge.

### The pose's distance

The same radius reaches the pose as the `Distance` feature: the radius within the zone, 0 at
`rig.zone_min_radius` and 1 at `rig.zone_max_radius`, clamped (`Rig.zone_distance`, carried as
`PanoramicAnnotation.zone_distance` and stamped by perception). It is a read-out, never a gate. Without a
reading or without a zone it is absent. It inherits the distance's limits, and at a seam it is the primary view's,
so it can step when the primary changes camera.

### The box bottom is not the feet

The detector puts its box bottom below the feet by a fixed pad in pixels. `foot_offset` is the correction, in
frame heights, applied in one place, `Rig._foot_px`, which both `estimate_distance` and `estimate_height` read. The
ROI itself is never rewritten, so `height_filter` and the crop still see the detector's box. It is a property of
the detector, not the site, so it is not in `rig`; it scales with `resolution` like `height_filter`.

`R` and `H` share the denominator, so they move together in a way that names the cause:

| cause                  | `R`                       | `H`                       | signature        |
|------------------------|---------------------------|---------------------------|------------------|
| wrong horizon row      | short                     | short by the same factor  | `H/R` constant   |
| wrong `camera_height`  | scales                    | scales                    | `H/R` constant   |
| box a fixed % too tall | short by a constant %     | wrong, constant           | `H` flat         |
| box a fixed px too low | error grows with distance | falls with distance       | `H/R` falls      |

The last row is what `foot_offset` corrects.

### The tracker's height

`Rig.estimate_height`, on the same rows, is a pure pixel ratio:

    height = camera_height · (foot_px − top_px) / (foot_px − horizon_px)

The focal length, the field, the tilt, the distance and the camera radius all cancel, because the player and the
camera stand on one floor and one camera sees both feet and head. It is scale-free and parallax-free, so two
cameras at a seam must agree, which `seam.link_height` checks. It reads reach, not stature: arms up read about
2.2 m where arms down read 1.8 m; with the detector's pad uncorrected it reads low and falls with distance, the
signal `foot_offset` is tuned by. It is NaN, not a measurement, when the feet are at or above the horizon, past
`_MAX_HEIGHT` (3 m, above any real reach: feet a pixel below the horizon divide by almost nothing, and only a
mangled box reaches it), or when the box touches a frame edge (`_CLIP_MARGIN`): a cut head or feet, or a sliver at
a side edge, makes the ratio read plausible and wrong, which no bound can catch.

---

## Known limits

- `height_filter` is a fraction of the frame, so its meaning shifts with every frame height or tilt. It stays a
  fraction because the measured height is NaN for near players, whose box touches an edge.
- A square detector input would break the distance silently **(deduction)**. `square` sets
  `setKeepAspectRatio(True)` on the detector's `ImageManip`, so the network's input is letterboxed and a
  normalised ROI row stops mapping linearly onto a delivered row, the one assumption `estimate_distance` makes
  about the ROI.
- A stalled camera **(deduction)**. A camera that stops sending leaves its views TRACKED with a frozen
  `last_active` until `lost_timeout`. If one is a primary, the pose goes on without points from `detection_timeout`
  while another camera still sees the player, for up to `lost_timeout − detection_timeout`.
- A dropped REMOVED message **(deduction)**. The camera's tracklet queue is `maxSize=1, blocking=False`. If a
  REMOVED message were lost, the next holder of that device id would inherit the world.
