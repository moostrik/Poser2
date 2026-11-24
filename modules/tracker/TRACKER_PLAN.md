# Tracker plan

What is left in `modules/tracker`. From the package scan of 2026-11-24. hd_trio must look exactly as before, so no step changes what the one-per-camera tracker decides.

## A. The document

- A1. Write `modules/tracker/TRACKER.md`. It covers the two tiers, the one-per-camera tracker, `TrackerFrameSource`, and the panoramic tracker's design (identity, intake, tick, azimuth, seams, distance and height), which moves out of `apps/white_space/docs/TRACKING.md`. TRACKING.md keeps only what is White Space's own (its numbers, its settings file) and links to TRACKER.md. Why: the package has no document. Its design lives in an app's docs, and five module files point into the app's `TRACKING.md` or `CALIBRATION.md` (`panoramic/rig.py`, `rig_sync.py`, `settings.py` and two tests) **(seen)**.
- A2. Move the reasons out of docstrings and comments into TRACKER.md, so each docstring says what the thing is. That covers the panoramic `Tracker` docstring (26 lines), the comments in `_add_tracklet`, and the comments in `TrackerFrameSourceSettings` and `RigSettings` **(seen)**. While doing it, fix `ObservationStore.camera_sees_world`: its "one camera never sees one person twice, the device de-duplicates" contradicts `tracking.md` and the per-tick collapse **(seen)**.
- A3. TRACKING.md's "Open" section leaves the document. `flip_v` becomes B12. The plan-view idea goes to `WHITE_SPACE_PLAN.md`. The square-input, stalled-camera and dropped-REMOVED items go into TRACKER.md as known limits, marked **(deduction)**. TRACKER.md also states that `height_filter` is a fraction of the frame and shifts with frame height and tilt; it stays a fraction because the measured height is NaN for near players, whose box touches an edge.

## B. The code

- B1. Unit tests for the one-per-camera tracker (add, update, lose, retire, the add filters), driven synchronously like the panoramic tests. Why: it has none **(seen)**, and B2 to B12 must leave hd_trio's decisions unchanged.
- B2. Give each class one name: `PanoramicTracker`, `PanoramicTrackerSettings`, `PanoramicAnnotation`, `OnePerCamTracker`, `OnePerCamTrackerSettings` in their own files, with no `as` aliases in `__init__.py`. Why: the package has two classes called `Tracker` and two called `TrackerSettings`, renamed only at its boundary **(seen)**. Settings files do not change, because class names are not keys **(deduction)**.
- B3. Remove `tracker_base.py`. `BaseTracker` is an ABC that shares no code, and no caller types against it **(seen)**. `TrackerAnnotation` is an empty base class; it becomes a `Protocol` in `tracklet.py` for what `TrackerFrameSource` reads (`world_angle`, `zone_distance`). Then the frame source no longer imports the panoramic `Annotation` (the `isinstance` check in `process`, **seen**).
- B4. Use `utils.Broadcast` for the callbacks of both trackers and the frame source. Why: there are three hand-written lists, all called under a lock, and the trackers' lists stop at the first failing callback **(seen)**.
- B5. In both trackers, `stop()` sets the update event and `run` waits without the 0.1 s timeout. The one-per-camera `stop()` joins only a thread that has started. Why: the timeout only polls for stop, so stop takes up to 100 ms. `OnePerCamTracker.stop()` before `start()` raises `RuntimeError` from `join` **(seen)**.
- B6. Fold `onepercam/` into one root file, `one_per_cam_tracker.py`, with `TrackletStore` becoming a plain dict in the tracker. Why: it is a folder of two files. The store's lock guards a dict that only the tracker thread touches **(seen)**.
- B7. Change the constructor to `OnePerCamTracker(settings, num_cams)`. Today the parameter is called `num_trackers`, it is stored as `_num_cams`, and the apps pass `max_players` **(seen)**. Its slots are cam ids. Behavior stays the same while `max_players` ≥ `num_cams` **(deduction; the step checks each app's settings file)**.
- B8. Add field descriptions to `OnePerCamTrackerSettings`. None of its seven fields has one **(seen)**.
- B9. Remove `TrackerFrameSource._batch_id_counter`. It is written and never read **(seen)**.
- B10. Rename the one-per-camera `tracklet_min_age` and `timeout` to the panoramic `age_filter` and `lost_timeout`, and update the keys in the four settings files (deep_flow, low_flow, hd_trio studio and umu) with the same values; `age_filter`'s default becomes 3 in both trackers, the value every settings file holds. The `add_*`/`update_*` thresholds keep their names: `add_height_threshold` and `update_height_threshold` are a pair (new and tracked players), and the panoramic `height_filter` is one value for both. Why: the same filter has two names **(seen)**.
- B11. Split `Tracklet.id` into `track_id` and `world_id`. `track_id` is the player slot on emitted and observation copies, None while a world waits for a slot; in the one-per-camera tracker it is the cam id. `world_id` is the identity in the panoramic store, which is never reused. `Annotation.player` goes, because it repeats `track_id` on the observation copies. Rename `external_id` to `device_id`, and `external_age_in_frames` to `device_age` with it. Callers outside the package: `modules/render/modules/tracker/panoramic/marks.py` (`tracklet.id` for the world and the rejected test; `annotation.player` four times), and `apps/white_space/tracker_journal.py` (`in_item`, `obs_item`). The journal's `LEGEND` keys stay as they are (`world`, `ext`, `player`), so its files keep reading. `modules/board` only names the type. Why: `id` carries two meanings, and the glossary says `track_id`. The rules call the camera's id the "device id" **(seen)**.
- B12. Make the row model follow `flip_v`. `flip_v` is a per-camera `Field.INIT` value (`cam_0`…`cam_3`), so the app passes each camera's `flip_v` to the tracker's constructor as fixed structure, and `Rig` turns that camera's boxes over with the camera's `flip_v_roi` before it reads their rows (distance, height, far edge). `frame_window` keeps its one meaning, the window the warp makes. The unit test runs a point through `warp_mesh_points` with `flip_v` on and checks that `Rig` reads the same elevation as without. The step first confirms that the OAK-D detector runs on the warped frame, so its boxes are in delivered rows (`oakd/pipeline.py`, `add_warp` → `frames`; inferred). Why: with `flip_v` on, every distance and height goes wrong and `link_height` stops vetoing; it is dormant, since all cameras run `flip_v: false`. `warp._project_grid` reads delivered row Y from unflipped row `out_h − 1 − Y`, and `RigSync._set_frame` never flips **(seen)**. The flip does not go into `frame_window` with a negative focal, because `FrameWindow`, `projection` and `warp` all read a focal ≤ 0 as "no window" (module review's feedback).

## The rules it touches

- `CLAUDE.md` Docstrings, "A docstring says what the thing is": A2
- `docs.md` "A component is described in its own document": A1
- `docs.md` "Put open questions and unbuilt work in the package's or app's plan": A3
- `CLAUDE.md` Testing, unit-test infrastructure: B1
- `CLAUDE.md` Naming, one term everywhere: B2, B7, B10, B11
- `CLAUDE.md` Types, "Use a `Protocol` for what a consumer needs …, an `ABC` for a family of classes that share code": B3
- `CLAUDE.md` Concurrency, "A callback list is a `utils.Broadcast`" and "A failing callback does not stop the others": B4
- `CLAUDE.md` Packages, "Prefer no folder for one or two files": B6
- `CLAUDE.md` Settings, "Prefer a description for every field": B8
- `CLAUDE.md` API evolution, remove obsolete pathways: B9
- `CLAUDE.md` Composition, "Pass collaborators and fixed structure … through constructors": B12
- `CLAUDE.md` Composition, "Fix a problem where it is made": B12
