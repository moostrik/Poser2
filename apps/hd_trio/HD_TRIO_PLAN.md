# hd_trio's plan

What is next for hd_trio, the app in [HD_TRIO.md](HD_TRIO.md): bring it in line with deep-flow's refactored modules,
step by step, module by module, then install it on location. **(seen)** marks what was read in the code (deep-flow at
cdd06cc4b), **(deduction)** what is inferred.

`main` is the hd_trio running at the museum, the working version; deep-flow is the target. Each pipeline is rebuilt
in turn: camera and perception, flow and render, pose. low_flow is the example. The three OAK-D cameras, one player
each, one fluid per screen, the sequencer's states, the intro figure, the Art-Net bars and the OSC to Max stay what they
are; old `.h5` pose recordings are read only by the research converter (h5py), and hd_trio writes none
(his card 2026-12-09). The OAK-D keeps its reprojection (rotation, mirror, warp, not cylindrical). It need not look
as it does today. Each topic moves its own settings into the tab of main's section that builds it, in the data's order
(camera, perception, pose, flow, render, sequencer, inout), and updates the documents it makes stale.

## A. The app's wiring and settings (proposals from the scan of 2026-12-09)

1. **The states in the render.** Problem: `render_states.py` sits at the app's root, imports the render's internal
   `render/chain.py`, and the render imports it back; `StateLayer` holds a `settings` it never reads, `_lerp` has no
   caller, and its docstrings, and the render's comment before the state change, say the states control settings,
   which none does **(seen)**; `StateLayer` is called a layer but owns no texture **(seen)**. The states also read the
   player's `MotionTime` themselves, from the live board at `Stage.LERP`, outside `render.stage` and the freeze
   **(seen)**. Whoever changes a state reads the wrong contract. Fix: `render_states.py` moves into `render/`;
   `StateLayer` becomes `RenderState`; the unused `settings` and `_lerp` go; the render reads the motion time once at
   `render.stage`, on the frozen board, and hands it to each state, which reads no board (his card 2026-12-09); the
   docstrings say what the states do: compose the final picture and set the similarity scale. HD_TRIO.md's sequencer
   section names `render_states.py`.
2. **The similarity takes its input, at the render's one pose stage.** Problem: the fluid's weights read the motion
   and the similarity at `render.stage`, the similarity reads them at `flow.similarity.stage` **(seen)**; set apart,
   the fluid and the similarity answer different moments, and `render.stage`'s description names "flow/fluid/color
   layers", of which only the fluid reads it. `SimilarityLayer` reads the board itself and takes the sequencer's scale
   by a side method, `set_similarity_scale` **(seen)**, the shape the fluid's `set_motion` had; what drives it is not in
   one place. It runs in `TICK_LAYERS`, before `_run_fluids` **(seen)**. Fix: the render reads each camera's frame once
   at `render.stage` and builds from it the fluid's input, the similarity's and the states' motion time (A1); a
   `SimilarityInput` with the own player's motion, the players' similarities, the number of active players and the
   scale, handed with `set_input`; the similarity leaves `TICK_LAYERS` (`CHAIN`'s `tick=True`) and updates right after
   its `set_input`; the layer reads no board, and its `set_similarity_scale` goes. "Scale" is the one word for it in
   the states, the render and the input. `render.stage`'s description says what it is; `flow.similarity.stage` goes,
   from the settings files and presets too. HD_TRIO.md's similarity paragraph ("It runs every tick, after every
   camera's color") follows. Check: `test_settings_files`, `test_flow_settings_files`, and a short -sim run by eye
   through ENJOY and PLAY.
3. **The similarity's exponent by its name.** Problem: `motion_exponent` raises the similarities, not the motion
   (`SimilarityLayer.update`), and its description says "Similarity response curve" **(seen)**; the panel's name
   misleads. Fix: `similarity_exponent`, in the code, the settings files, the flow presets and HD_TRIO.md's similarity
   paragraph. Check: `test_settings_files`, `test_flow_settings_files`.
4. **The app's class name.** Problem: `HDTrioMain` beside `HdTrioRender`, `HdTrioSequencer` and the other apps'
   `DeepFlowMain`, `LowFlowMain` **(seen)**. Fix: `HdTrioMain`.
5. **The cameras made once.** Problem: `HDTrioMain.__init__` writes the OAK-D's construction twice, for a recording
   played on the device and for live, which differ only in `clips` **(seen)**; a change to one misses the other. Fix:
   one construction with `clips=self.player`.
6. **Descriptions on the panel.** Problem: 4 fields (`_OscSoundSettings.stage`, `_DataLayerSettings.stage`,
   `max_players`, `input_fps`) and 54 groups in `settings.py` have no description **(seen)**; the panel shows them
   bare. Fix: one short line each.
7. **The document's inout and color text.** Problem: HD_TRIO.md does not describe the OSC to Max or the Art-Net bars
   (a hand-set fill per player, `inout.artnet_0..2`), and the color stage's settings sentence breaks off ("and the pose
   monitor's lines with their `player_color` on, else their own `color`") **(seen)**. Fix: an inout section; the
   sentence whole.
8. **Typing.** Problem: `HdTrioSequencerSettings.durations` is `Field[list]`, `_cam_share` and `_model_share` are bare
   `list`, and `_on_straighten`'s argument has no type **(seen)**. Fix: `list[float]` and the element types.

## Open

- **Where the similarity's threshold and curve live.** `SimilarityLayer` thresholds, raises and eases the similarity
  and the motion in the render, while the fluid weights by the raw similarity, so the screens read two versions of one
  value **(seen)**; CLAUDE.md gives a threshold on a pose value to the pipeline, RENDER_PLAN.md keeps these in the
  layer. Move them into the pose pipeline's similarity, one value for both (a pipeline change and a settings move), or
  keep them in the render, an exception to the rule? Decided with the pose pipeline's work, later (his word,
  2026-12-09).
- **The view window's shape.** It is stated three times: `view.window.dst_aspectratio`, `view.width` × `view.height`
  and `OUTPUT_WIDTH` × `OUTPUT_HEIGHT` **(seen)**; set apart, the view is stretched onto the output **(deduction)**.
  State it once, from the output's shape, when the centering is reworked.

## On location (later)

The refactored app goes to the site PC, which runs the old hd_trio until these pass (Matthias, 2026-12-06).

- **The camera test.** Problem: hd_trio's cameras on location (OAK-1 W, IMX378 at `P1080`) have not run the
  refactored camera code; its lens intrinsics are asked for the full sensor width while the mode reads the middle
  3840 of 4056 columns, so the focal is about 5 % short **(deduction)**; the fix is the camera plan's (its Open,
  [CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). To do at the first open: each unit's `lens:` line reads
  about 92°, a straight edge stays straight from side to side, the frame rate and drops per camera on the pinned bar
  hold over a sequencer run, and a live recording with `mirrored` on (a live frame comes with `flip_h` on, which a -sim clip
  does not) plays back by hand with its poses on the figure.
- **The security and system audit.** Problem: the site PC runs unattended for weeks and has not been checked
  since the old app was installed **(site fact)**. To do, written down per item in HD_TRIO.md's install section:
  Windows and driver updates held as smile's rig is (README, "New PC"); what starts at login; automatic login and
  the account it uses; remote access in use, its accounts and passwords; the firewall's open ports, only what the
  installation needs (OSC to Max, Art-Net) on its network; the antivirus's exclusions; power and sleep settings; the
  clock's time source; disk space and where the logs and recordings grow; the installed Poser2 commit and venv.

## The rules it touches

- Keep settings files in sync with code changes: A2, A3
- Name a concept by its textbook word, and use that one word everywhere the concept appears: A2, A3, A4
- Inside a package, prefer writing code that does the same once: A2, A5
- Prefer a description for every field and panel shown to the user: A6
- A document states the what, the how and the why: A7
- Use modern typing (`list[T]`, `dict[K, V]`, `X | Y`): A8
- Remove obsolete pathways instead of leaving parallel legacy ones: A1
- `Layer`: owns its FBO or texture: A1
- Rely on running the real-time system for integration: the on-location camera test
