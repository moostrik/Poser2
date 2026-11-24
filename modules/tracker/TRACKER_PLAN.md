# Tracker plan

What is left in `modules/tracker`. From the package scan of 2026-11-24. hd_trio must look exactly as before, so no step changes what the one-per-camera tracker decides.

## A. The document

- A1. Write `modules/tracker/TRACKER.md`. It covers the two tiers, the one-per-camera tracker, `TrackerFrameSource`, and the panoramic tracker's design (identity, intake, tick, azimuth, seams, distance and height), which moves out of `apps/white_space/docs/TRACKING.md`. TRACKING.md keeps only what is White Space's own (its numbers, its settings file) and links to TRACKER.md. Why: the package has no document. Its design lives in an app's docs, and five module files point into the app's `TRACKING.md` or `CALIBRATION.md` (`panoramic/rig.py`, `rig_sync.py`, `settings.py` and two tests) **(seen)**.
- A2. Move the reasons out of docstrings and comments into TRACKER.md, so each docstring says what the thing is. That covers the `PanoramicTracker` docstring (26 lines), the comments in `_add_tracklet`, and the comments in `TrackerFrameSourceSettings` and `RigSettings` **(seen)**. While doing it, fix `ObservationStore.camera_sees_world`: its "one camera never sees one person twice, the device de-duplicates" contradicts `tracking.md` and the per-tick collapse **(seen)**.
- A3. TRACKING.md's "Open" section leaves the document. `flip_v` is built (the row model follows it). The plan-view idea goes to `WHITE_SPACE_PLAN.md`. The square-input, stalled-camera and dropped-REMOVED items go into TRACKER.md as known limits, marked **(deduction)**. TRACKER.md also states that `height_filter` is a fraction of the frame and shifts with frame height and tilt; it stays a fraction because the measured height is NaN for near players, whose box touches an edge.

## The rules it touches

- `CLAUDE.md` Docstrings, "A docstring says what the thing is": A2
- `docs.md` "A component is described in its own document": A1
- `docs.md` "Put open questions and unbuilt work in the package's or app's plan": A3
