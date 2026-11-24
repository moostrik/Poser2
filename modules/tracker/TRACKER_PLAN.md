# Tracker plan

What is left in `modules/tracker`, from the package scan of 2026-11-24 at d3ecfb33.

## A. The code

- A1. `OnePerCamTracker.submit_cam_tracklets` queues the `CameraTracklets` as they came and converts them on the tracker's thread, as `PanoramicTracker` does. Why: it runs `Tracklet.from_camera` on the camera's callback thread **(seen)**. hd_trio decides as before: the times come from the message, and an empty message changes nothing in `_add_tracklet`.
- A2. Both trackers' `_running` becomes an `Event`. Why: a plain `bool` is the lifecycle signal shared with the thread (`start`, `stop`, `update`, `run`) **(seen)**.
- A3. `OnePerCamTracker._replace` loses its LOST branch. Why: a LOST update goes to `_set_status`, so `max(old.last_active, …)` never runs; it is the store's leftover **(seen)**.
- A4. Ties by id in `Seams`: `_collapse_pairs` keeps the world with the earliest `created_at`, and between equal ones the lower world id; `pick_primary` breaks each of its `max` ties (over `edge` and `last_active`) by the lower `obs_id` instead of the order of `members()`, a set. A test for each tie. Why: both ties fall to iteration order today; ids are handed out in order **(seen)**. Which world survives a merge decides the slot when both hold one (`PlayerSlots.merge`), so the age stays `created_at`.
- A5. "player" in the panel text: the descriptions of `dead_zone`, `link_angle` (`SeamSettings`), `zone_filter`, `reacquire_angle`, `same_cam_angle`, `lost_timeout`, `players`, `waiting` (`PanoramicTrackerSettings`), the `RigSettings` docstring, and `detection_timeout` (`TrackerFrameSourceSettings`) still say person or people **(seen)**.
- A6. A description for `PanoramicTrackerSettings.fov`, the one field without one **(seen)**.
- A7. `Tracklet` becomes generic over its annotation: `Tracklet[PanoramicAnnotation]` in the panoramic store, seams and channels, `Tracklet[None]` from the camera, and every caller names its parameter (no default before Python 3.13): `modules/board` (`observations.py`, `tracklets.py`), `TrackerFrameSource.set_tracklets` (both trackers' tracklets), `marks.py` and `test_marks.py`, the white_space journal and its test, and TRACKER.md. The 20 `isinstance(…, PanoramicAnnotation)` checks in `panoramic_tracker.py` and `seams.py` go. First confirm with pyright on `tracklet.py` alone that the frozen dataclass is covariant. A type-only commit; the tests pin the behavior. Why: `Tracklet.annotation` is the `TrackerAnnotation` protocol, so the panoramic code narrows a type it always has **(seen)**.

## The rules it touches

- `CLAUDE.md` Concurrency, "A callback only hands the item over and returns": A1
- `CLAUDE.md` Concurrency, "Use `Lock` and `Event` for shared mutable state and lifecycle signals": A2
- `CLAUDE.md` API evolution, remove obsolete pathways: A3
- `tracking.md` "Break ties by an id handed out in order, never by a timestamp": A4
- `tracker-panoramic.md` "Break ties between observations by `obs_id`": A4
- `glossary.md` "A person in panel text and docs: player": A5
- `CLAUDE.md` Settings, "Prefer a description for every field and panel shown to the user": A6
- `CLAUDE.md` Types, "Fix a type error in this order: correct the annotation, narrow with `assert` or `isinstance` …": A7
