# hd_trio's plan

What is next for hd_trio, the app in [HD_TRIO.md](HD_TRIO.md): bring it in line with deep-flow's refactored modules,
step by step, module by module, then install it on location. What spans the apps is in the
[refactor's plan](../../REFACTOR_PLAN.md), A2. **(seen)** marks what was read in the code (deep-flow at
cdd06cc4b), **(deduction)** what is inferred.

`main` is the hd_trio running at the museum, the working version; deep-flow is the target. Each pipeline is rebuilt
in turn: camera and perception, flow and render, pose. low_flow is the example. The three OAK-D cameras, one player
each, one fluid per screen, the show's states, the intro figure, the Art-Net bars, the OSC to Max and the `.h5` pose
recordings (kept readable) stay what they are. The OAK-D keeps its reprojection (rotation, mirror, warp, not
cylindrical). It need not look as it does today. Each topic moves its own settings into the tab of main's section
that builds it, in the data's order (camera, perception, pose, show, flow, render), and updates the documents it
makes stale.

## A. Camera and perception

- **A1.** hd_trio builds its own PC perception pipeline from the modules' stage parts, as low_flow's PC route does.
  Today the OAK-D runs YOLOv8n and its tracker (`ModelPipeline.PERSONS`), the PC tracks the device's tracklets
  (`PerCamTracker`, driven by a tracklet `CameraSync` at the newest stamp) and runs RTMPose-l and RVM on the crops
  **(seen)**: two devices decide one player, and OAK-D perception is to be deprecated. The camera runs
  `ModelPipeline.OFF`; per camera the PC's person detector (YOLO26n) and OC-SORT tracker, then the crop, RTMPose-l
  and RVM; the tracklet `CameraSync` goes. low_flow's `PcPerception` is only the example for it; once
  hd_trio's runs, low_flow's PC route can go (Matthias, 2026-12-06). The tracker's settings move from
  the camera tab to perception; the perception join's from pose. The models' rates are settings, as low_flow's: the
  person detector and the segmentation every frame (the mask gates the motion, which runs per capture, and RVM
  carries memory from frame to frame), the pose every other frame, carried to the render's tick by the lerp stage.
  The render stays at 60 fps whatever the camera's rate. The old 23 fps (the OAK-D's own model's limit) goes: the
  camera runs at 30 or 60, chosen by A's check. With the OAK-D's model gone, -sim plays on the PC again:
  `camera.replay` back on in `studio.json` and `umu.json` **(seen: off since 2026-12-06, right only for the OAK-D's
  model)**. The YOLO26n engine is copied into `apps/hd_trio/data/models`, which holds only
  `yolov8n_coco_512x448.trt` **(seen)**. HD_TRIO.md's camera and perception sections follow.
- **A2.** The render reads the perception join. Today the render reads the separate crop and segmentation board
  slots, so a crop, its mask and its pose can come from different captures **(seen)**. hd_trio's `RenderBoard` takes
  `PerceptionFrameStoreMixin` (`modules/board`) and the join feeds `board.set_perception_frame`, as in low_flow; the
  store replaces `set_crop_images` and `set_segmentation_images`; the center layers cut their own steady view from
  the camera image at the LERP box and map the mask from the model's crop space by a GPU resample (the cost: a GPU
  cut per player and the resample **(deduction)**; "a clean pipeline is worth more", Matthias, 2026-11-25).
- **A3.** Each camera's recording holds that camera's truth: its tracklets with its players, and their poses, as
  the flow apps' camera pipeline records them; nothing that spans cameras goes in (Matthias, 2026-12-07). Today it
  records the uploader's OC-SORT tracklets, which carry no players, with `TrackletTrackCodec(players=False)`
  **(seen)**; the player is picked later, per camera message, in `PerCamTracker._add_tracklet` **(seen)**.
  `PerCamTracker` hands on each camera message as the OAK4 camera's (`SlotJoin`, `CameraPlayers`) does: every box
  the camera's OC-SORT tracks, each named with its player slot (`track_id`, None when not picked), and that camera's
  players (`CameraTracklets.players`); the player's expiry (REMOVED) runs per camera message, as the camera's
  `expired_slots` does each frame, not once per tick for all cameras **(seen)**; the recorder records that in place
  of the uploader's, with `players=True`, no recorder change. The message keeps the camera message's `cam_id`,
  `timestamp`, arrival and `straightened` (the codec refuses `straightened=False`; the join matches by timestamp). An
  empty frame still runs the expiry and sends its message: `_add_tracklet` today returns at once on an empty message
  and takes `cam_id` and the time from `tracklets[0]` **(seen)**, so both come from the `CameraTracklets` itself. A
  REMOVED player shows once in that camera's players (as `CameraPlayers` does) and still reaches the tick's dict once
  before it is deleted (Video and Camera's review, 2026-12-07). A replay plays only the video, as
  the live camera now gives only images; the tracklets are the record. An old show recording plays through the PC
  detector.
  The session's `.h5` pose recorder and the intro recorder stay, their format unchanged.

## B. Flow and render

- **B1.** The flow runs low_flow's stages, with hd_trio's center system as its view: color, motion
  (`LucasKanadeFlow2D`), bridge (`Bridge2D`), fluid (`Fluid2D`), one fluid per screen. Today it runs its own copies:
  `GradientFlow` on the centered mask, per frame, no time step, no gate; `SmoothTrail`, which decays per frame
  ("delta_time unused") so the trail's length follows the frame rate; its own density and temperature bridges
  **(seen)**. The motion takes the centered camera image, gated by the centered mask; each player's density takes
  the track's color through the color stage **(deduction: where exactly is settled at the build)**; the
  temperature from the image's colors goes. The flow gets a tab of its own, out of render.
- **B2.** The fluid's per-player values are inputs, not settings. Today the three fluids share one settings object
  and the render writes `fluid.density.fade_time` once per camera each tick before any fluid steps, so every screen
  fades with the last camera's player **(seen; the effect: deduction)**; the show's states write `similarity_scale`
  and the center geometry's `stage` **(seen)**. Each fluid's input takes its fade time and each injection's weight
  (the own player's motion, another player's similarity × the show's scale) per tick; `render_states` hands the scale
  and the stage to the layers by a method. `similarity_scale` is no setting any more (nor `CenterGroup`'s and the
  silhouette layer's, which only share it down); the user's `stage` keeps a `DISPLAY` `stage_used` beside it. The
  settings stay the user's, one for all three screens.
- **B3.** The copies go. Today `apps/hd_trio/flow` (~1900 lines) and `render/layers/flow` (~720) copy or fork the
  modules' flow and its layers; `time_step.py` and `wall_mode.py` are byte-identical to `modules/flow`'s **(seen)**.
  Both folders are deleted, with `DensityColorize` and the injection channel limit (4 per fluid).

## C. Pose

- **C1.** hd_trio's pose pipeline runs low_flow's stages: raw, clean, smooth (the new point estimator), lerp. Today
  it still has PREDICT, its settings files name it (`front_stage`), and `PoseGroup` is grouped by feature while the
  pipeline runs by stage **(seen)**. `PoseGroup` holds `raw`, `clean`, `smooth`, `lerp`, each with its steps in run
  order and its window; `SimilarityFeature`, which holds two analyses, a smoother, an interpolator and the sticky
  filler from different stages **(seen)**, splits into the stages they run in.
- **C2.** The similarity and the correlation keep their inputs. Both read the smooth stage's windows: `Angles`
  (players × frames × joints), `AngleMotion` (players × frames) and, for the similarity, `AngleVelocity`; each
  returns a row per player of `max_players` (per pair) **(seen)**. The new smooth stage gives exactly these
  **(deduction)**; its velocity is now from the points, not a frame difference, so `velocity_tolerance` is set
  again by eye. Their windows in seconds and the similarity's spring follower at lerp are POSE_PLAN A2 and A4, the
  pose thread's; this step takes them as built there.
- **C3.** The render rate reaches the pose by a callback. Today main binds the window's `avg_fps`, a `DISPLAY`
  reading, and copies it into `SetupSettings.render_fps`, shared into the pose's `output_frequency` **(seen)**. The
  window hands its measured rate to main by a callback; `render_fps` goes.

## D. The show and its settings

- **D1.** The show's tab follows the pose. Today sound and Art-Net sit in `inout` before the pose that feeds them,
  `session` last, `panel` between render and session; main builds the OSC sound before the pose pipeline; the intro
  recorder is built in main's session section but set in render; main's DETECTION section holds only
  `configure_features` **(seen)**. One show tab after pose (sequencer, intro, sound, Art-Net bars); the recorder and
  the window cards in render, as in the flow apps.
- **D2.** The fields with no reader go. Today `PcGroup.max_players`, `SimilarityFeature.max_players`,
  `OakGroup.num_cams` and `SessionGroup.num_cams` are shared in and read by nothing **(seen)**; `max_players` and
  `num_cams` stay once, at the root.
- **D3.** The last `Field.READWRITE` fields that only the user writes become `EDIT`: `ArtNetBarsSettings.bar`,
  `SessionGroup.name` (or the OSC group id, the user's controller), `IntroSequenceSettings.source_track` (repaired
  when the recording lacks it) and `arm_record` (cleared when its recording stops). With B2 and C3, none is left.

## E. Checks

| Step | Check |
|------|-------|
| each | hd_trio's tests and pyright; the app started |
| A    | -sim on `apps/hd_trio/data/test_video/intro_1` with the PC detector: the clip's players (two; camera 2's clip is empty) found and kept, their poses on the figure. Then 30 against 60 fps: intro_1 is recorded at 23 fps, so two short studio recordings, three players (Matthias), one at 30 and one at 60, each played back with the same model rates and read for the render's rate, the GPU time per frame and the drops per model; the rate that holds the render at 60 goes in the studio file, umu's measured on its machine at F1 |
| B    | -sim: the fluid on the three screens, each fading with its own player; rough look only |
| C    | the new estimator by eye (Matthias): jitter at rest, `rest_speed`, `max_horizon`; what is seen goes to the pose thread, which tunes it. Then the fluid's look tuned for real |
| D    | one new hd_trio recording through the rebuilt app at the studio, three players; it becomes the -sim default |

## F. The install on location

The refactored app goes to the site PC, which runs the old hd_trio until these pass (Matthias, 2026-12-06).

- **F1.** The camera test. Problem: hd_trio's cameras on location (OAK-1 W, IMX378 at `P1080`) have not run the
  refactored camera code; its lens intrinsics are asked for the full sensor width while the mode reads the middle
  3840 of 4056 columns, so the focal is about 5 % short **(deduction)**; the fix is the camera plan's (its Open,
  [CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). To do at the first open: each unit's `lens:` line reads
  about 92°, a straight edge stays straight from side to side, the frame rate and drops per camera on the pinned bar
  hold over a show, and a live recording with `mirrored` on (a live frame comes with `flip_h` on, which a -sim clip
  does not) plays back by hand with its poses on the figure.
- **F2.** The security and system audit. Problem: the site PC runs unattended for weeks and has not been checked
  since the old app was installed **(site fact)**. To do, written down per item in HD_TRIO.md's install section:
  Windows and driver updates held as smile's rig is (README, "New PC"); what starts at login; automatic login and
  the account it uses; remote access in use, its accounts and passwords; the firewall's open ports, only what the
  show needs (OSC to Max, Art-Net) on the show network; the antivirus's exclusions; power and sleep settings; the
  clock's time source; disk space and where the logs and recordings grow; the installed Poser2 commit and venv.

## The rules it touches

- Settings connect the user and a component, not two components: B2, C3
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it: B2, C3
- When a panel's groups or their order read wrong, fix the classes they come from, not the panel: A1, B1, C1, D1
- Remove obsolete pathways instead of leaving parallel legacy ones: A1, A2, B3
- Keep presets and settings schemas in sync with code changes: every topic (`umu.json`, `studio.json`)
- Rely on running the real-time system for integration: E, F1
