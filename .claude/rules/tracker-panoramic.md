---
description: The panoramic tracker — cross-camera identity on the camera rig
paths:
  - "modules/tracker/panoramic/**"
---
# Panoramic Tracker Guidelines

## Geometry

- Compare cameras only by world azimuth
- Edge, overlap, dead-zone, hysteresis and re-acquisition tests use the camera's local angle
- Correct the world azimuth at the fixed `rig.parallax_radius`, never at a measured distance
- Keep behavioral gates in degrees, fractions or seconds, never in meters; the measured distance only feeds read-outs and the far-edge filter
- Check `height_is_measured` on both readings before comparing two heights

## Identity

- Two active views from one camera are one person while their fresh boxes agree within `same_cam_angle`
- Intake joins only LOST anchors (`reacquire_angle`), never a simultaneous track: a one-shot match against the store can be stale
- Cross-camera links and collapse refuse a world the camera already sees actively
- Observations are immutable
- A world id changes only through `ObservationStore` (`add`, `merge_worlds`, `detach`)
- Player slots are assigned and freed only inside `ObservationStore`
- The tracker emits only slotted worlds, keyed and id-stamped by slot
- Apply the intake filters before any identity branch
- A filtered observation already tracked goes LOST with its newest box, and its `last_active` does not advance
- Never filter on freshness in the tracker; staleness is the consumer's call
- Never emit a LOST primary while another view of that world carrying dead-zone weight is active
- A view inside `seam.dead_zone` does not take over from one that carries weight

## Threads

- Write the `Rig` only on the tracker thread (`RigSync.apply`); other threads read the published DISPLAY fields or `column_to_azimuth`
