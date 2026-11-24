# Tracker plan

What is left in `modules/tracker`, from the package scan of 2026-11-24 at d3ecfb33.

## A. The code

- A5. "player" in the panel text: the descriptions of `dead_zone`, `link_angle` (`SeamSettings`), `zone_filter`, `reacquire_angle`, `same_cam_angle`, `lost_timeout`, `players`, `waiting` (`PanoramicTrackerSettings`), the `RigSettings` docstring, and `detection_timeout` (`TrackerFrameSourceSettings`) still say person or people **(seen)**.
- A6. A description for `PanoramicTrackerSettings.fov`, the one field without one **(seen)**.
- A7. `Tracklet` becomes generic over its annotation: `Tracklet[PanoramicAnnotation]` in the panoramic store, seams and channels, `Tracklet[None]` from the camera, and every caller names its parameter (no default before Python 3.13): `modules/board` (`observations.py`, `tracklets.py`), `TrackerFrameSource.set_tracklets` (both trackers' tracklets), `marks.py` and `test_marks.py`, the white_space journal and its test, and TRACKER.md. The 20 `isinstance(…, PanoramicAnnotation)` checks in `panoramic_tracker.py` and `seams.py` go. First confirm with pyright on `tracklet.py` alone that the frozen dataclass is covariant. A type-only commit; the tests pin the behavior. Why: `Tracklet.annotation` is the `TrackerAnnotation` protocol, so the panoramic code narrows a type it always has **(seen)**.

## The rules it touches

- `glossary.md` "A person in panel text and docs: player": A5
- `CLAUDE.md` Settings, "Prefer a description for every field and panel shown to the user": A6
- `CLAUDE.md` Types, "Fix a type error in this order: correct the annotation, narrow with `assert` or `isinstance` …": A7
