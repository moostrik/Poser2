# hd_trio's plan

What is next for hd_trio, the app in [HD_TRIO.md](HD_TRIO.md); what spans the apps is in the
[refactor's plan](../../REFACTOR_PLAN.md).

## A. The recorder

With the app's refactor ([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)), tested with the refactored app; how the recorder
works is in [RECORDING.md](../../modules/recording/RECORDING.md):

- A1. hd_trio: its wiring (the tracklets from each camera as they come, `expect_parts` per camera, `expect_poses` per
  camera and set), as white_space's is wired.

## B. Its render after the data pipeline's refactor

For hd_trio's rebuild. Why: the camera's plan, topic D ([CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)),
takes box smoothing out of the data pipeline (D8) and joins hd_trio's crop, mask and pose of one capture time (D6):

- B1. The render reads the perception join, a crop with its mask and its pose of one capture time (topic D, D6), in
  place of today's separate board slots (`set_crop_images`, `set_segmentation_images`) **(seen)**.
- B2. The render cuts its own steady view window from the camera image at the LERP box (the `ChaseInterpolator` on `BBox`)
  and draws the pose and the mask in it, the mask mapped from the model's crop space by a GPU resample. The cost: a
  GPU cut per player and the resample **(deduction)**; "a clean pipeline is worth more" (Matthias, 2026-11-25).

## C. Its settings off READWRITE

`Field.READWRITE` is deprecated (SETTINGS.md, Access): eight of hd_trio's fields are declared with it, and the app logs
the warning for each. The field's owner decides its access: the user alone (`EDIT`), the user and a value in use the
code sets (`EDIT` plus a `DISPLAY` partner), or the code alone (`DISPLAY`, or no setting at all).

- C1. Only the user writes these, by hand or by an action of theirs; make them `EDIT`:
  - `ArtnetBarSettings.bar` (`artnet_bars.py`): no code writes it.
  - `SessionGroup.name` (`settings.py`): the user, or the OSC group id (`main._on_osc_group_id`), the user's
    controller.
  - `IntroSequenceSettings.source_track` (`settings.py`): the intro sequence replaces a track the recording does not
    hold (`IntroSequence`), a fix-up of an invalid value.
  - `IntroSequenceSettings.arm_record` (`settings.py`): the user arms it; `main` clears it when the armed recording
    stops, which consumes the press.
- C2. The show states write these per state, over the user's value; the layer takes the show's value through a
  method, draws with it when one is set, else the user's setting, and writes a `DISPLAY` `<name>_used` (`saved=False`):
  - `CenterGeometrySettings.stage` (`settings.py`): `render_states.set_geometry_stage`, every state.
  - `fade_time` (`flow/fluid_2d/fluid_settings.py`): `hd_trio_render` sets it every frame from the motion.
- C3. Only the code writes these; they are no setting of the user's:
  - `RenderSettings.similarity_scale` (`settings.py`): `render_states.set_similarity_scale`, every state, shared down
    to the silhouette layer's own `similarity_scale` (`modules/render/modules/pose/similarity_silhouette_layer.py`),
    which only hd_trio uses. Both fields and the share go: `render_states` keeps the scale and hands it to the layer
    through a method and to the fluid's similarities (`hd_trio_render`).
  - `SetupSettings.render_fps` (`settings.py`): `main._on_render_fps` reads the window's `avg_fps`, a `DISPLAY`
    reading no code may read, and shares it into the pose's `output_frequency`. The field goes: the window hands its
    measured rate to `main` by a callback, and `main` hands it to the pose, neither through settings.

## The rules it touches

- `CLAUDE.md` API evolution, update all affected call sites in the same change: A1
- Settings connect the user and a component, not two components: C2, C3
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it: C2, C3
- Code writes a user's setting only to follow the user's own act or to repair a value that cannot work; a value the
  code decides is a `Field.DISPLAY` beside it: C1, C2
