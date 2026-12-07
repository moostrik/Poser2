# White Space — Tracking

White Space's numbers for the panoramic tracker. How the tracker decides, and why, is in
[TRACKER.md](../../../modules/tracker/TRACKER.md). Companion to `CALIBRATION.md` (tuning the cameras and reading
the panorama), `STATES.md` and `LAYERS.md`.

- Everything here is code-verified unless marked **(site fact)** — told by the operator — or
  **(deduction)** — follows from the facts, not checked on hardware.
- Numbers assume the studio settings file: a rig of 4 cameras at R 0.36 m and 0.50 m high, `fov` 127, P720,
  tilt 15, the derived 960-row frame, the tracked zone R 1.5 – R 3.5. A table on another
  configuration names it.
- Every length is a radius from the fixture axis, as in `CALIBRATION.md`.
- `max_players` is 6: slots 0..5 are the ids everything downstream uses (`/pose/N`).

---

## Downstream

| consumer                   | what it takes                                                   |
|----------------------------|-----------------------------------------------------------------|
| `Perception`               | per player: `BBox` from the primary, `BBoxAzimuth` of the world |
| `AzimuthExtractor`         | `Azimuth` at the eyes from `BBoxAzimuth`, in the primary camera |
| show layers, state machine | pose frames only (`LAYERS.md`, *Inputs*)                        |
| panorama                   | every observation and rejected detection; primaries by `obs_id` |

Two clocks follow a player the cameras lose:

| after                                 | studio | what ends                                          |
|---------------------------------------|--------|----------------------------------------------------|
| `box_predictor.max_age`               | 1.0 s  | the pose's points: it goes on without them         |
| `lost_timeout`                        | 2.0 s  | the identity and its pose, so the player leaves the state machine; no more seam links or re-acquisition |

## Seam settings

What each setting decides is in [TRACKER.md](../../../modules/tracker/TRACKER.md), *Linking on a seam*. How to set
them from the panorama is in `CALIBRATION.md`, *Reading the panorama*.

| setting            | studio |
|--------------------|--------|
| `seam.dead_zone`   | 6.5    |
| `seam.link_angle`  | 15     |
| `seam.link_height` | 0.2    |
| `seam.hysteresis`  | 0.6    |
| `seam.hold`        | 0.5    |
| `reacquire_angle`  | 7      |

`link_angle` has to cover what two honest sightings disagree about: the body's own width re-projected, shrinking
with distance, plus the parallax residual (TRACKER.md, *Why the azimuth does not use the measured distance*):

| what the two cameras disagree about                          | R 1.5 | R 2.25 | R 3.5 |
|--------------------------------------------------------------|-------|--------|-------|
| a torso (one camera on the chest, the other on a shoulder)   | 5.9°  | 2.3°   | 0.85° |
| one arm held out sideways                                    | 15.1° | 6.1°   | 2.4°  |

Both are worst cases, so summing them is conservative:

|                            | R 1.5     | R 2.25   | R 3.5    |
|----------------------------|-----------|----------|----------|
| body, arms down            | 5.9°      | 2.3°     | 0.85°    |
| parallax residual at R 2.1 | 6.7°      | 1.0°     | 6.0°     |
| budget                     | 12.6°     | 3.3°     | 6.9°     |

At R 1.5 the budget exceeds the 12.2° the two pictures share there (`CALIBRATION.md`, *What the horizontal field
allows*), so near the fixture the link is tightest. A mark's field widens 5.8° before the two pictures overlap at
R 2.1, and exactly 0 at R 3.5, where the overlap band is derived.

A player arriving on a seam inside about R 1.5 sits within `dead_zone` of both field edges and is not picked up
until they move (the red bands overlap there, `CALIBRATION.md`, *Two axes, and the depth that varies*). Half a
player tracked from one frame edge is worse than no player. The play zone starts at R 1.35 for a separate reason:
the sectors stop meeting at R 1.0.

---

## Distance and height

At the recommended tilt — 16° at P800 or 12° at P720 — the lowest row with picture is 23.7° below the horizon:
1.14 m from the lens, which is the R 1.5 feet rule by construction. Each degree of horizon error moves the distance
by ≈0.15 m at 2 m, ≈0.9 m at 5 m, ≈1.7 m at 7 m; a tripod within ±1° still leaves roughly ±1 m at the far wall.

The far edge's precision, on a camera's axis:

|       | per pixel of foot row | per degree of horizon / tilt / roll |
|-------|-----------------------|-------------------------------------|
| R 1.5 | 0.5 cm                | 5 cm                                |
| R 3.5 | 3.4 cm                | 35 cm                               |

The far edge is the weak side and angle errors dominate; roll doubles at the seams, so the cameras are levelled
(`CALIBRATION.md`, *The horizon check*, *The mount readout*) before this is trusted. A player near the far edge
whose feet stay hidden for longer than `lost_timeout` drops out of the state machine while still in view (their pose without
points from `max_age`), and at a seam
a second camera's view of someone jumping is not linked until they land; the first camera still carries them.

`foot_offset` is **0.03** on the studio frame, ≈29 px of 960 rows, walked out on the rig **(site fact)**. The
procedure is in `CALIBRATION.md`, *Calibrating the metres*.

The pose's `Distance` (TRACKER.md, *The pose's distance*) is a read-out for the light and the sound (`SOUND.md`,
*Conversion table*). With the studio zone a pixel of foot row is 0.0025 of the range at the near edge and 0.017 at
the far edge **(deduction)**. The pose pipeline smooths it (`pose.distance.smoother`) and interpolates it to the
light's rate (`pose.distance.interpolator`), as it does the azimuth.

The height is accurate to the distance's relative error: a pixel of box noise is a centimetre, a degree of horizon
error is 9 cm at 1.5 m and 35 cm at 7 m. It rides on the annotation, prints on the label, and is the one thing
`seam.link_height` gates on; nothing in the installation consumes it.
