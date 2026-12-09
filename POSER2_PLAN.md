# Poser2 plan

What is not built or decided across the modules: what came out of the architecture research of 2026-12-09 and its
analysis (deep-flow at 1b21cbe24, read on the PC). **(seen)** is read in the code or in a
document of the repository, **(deduction)** is inferred, **(source)** is from a publication.

What the step rests on: the structure is sound and stays (the stages, the broadcasts, the board, the render on its
own clock, one stamp per frame, the import layering). The app's latency from capture to swap is measured in the
timing report, and deep_flow's baseline at head is in `modules/flow/TIMING.md` (*The app at head*). The tables that
show a long render tick and a wait in the uploader are November's, made with the PC's pose model on the GPU.

## A. Timing tables of setups that no longer run

Owner: the documents named below (the flow's, the perception's, low_flow's).

- **A1. Old whole-app timings read as today's.** The timing documents keep every table measured since 7 November.
  The app-wide ones were measured with the pose model on the PC's GPU, the particles on, or with recordings and
  probes that are gone, and each reads as the app today: on 2026-12-09 two of them were taken for today's render
  tick and uploader and made two questions the baseline then answered **(seen)**. A document describes what is
  built. To do: delete these sections, each whole with its tables and its text:
  - `modules/flow/TIMING.md`: *The stages*' opening table and text (to its first subsection), *The pose's share*,
    *The particles*, *The budget*, *The baseline*, and *Faster* with *The fluid*, *The particles*, *How each is
    judged* and *What sets the p95* (a list of changes not built belongs in a plan; *Measured* stays, the reasons
    for the changes kept and dropped), and *The 2D flow* (low_flow under its old name, the segmentation and the
    pose on its GPU).
  - `modules/perception/TIMING.md`: *How the outputs are checked*, *The refactor's steps, in the app*, *Each model
    alone, ONNX Runtime and TensorRT* (the refactor's before against after) and *The results handed on finished*;
    its opening sentence loses "and how their outputs held through the package's refactor".
  - `modules/flow/INPUT_THREADS.md`: *The hand-overs' waits*; in *The cadence* its first table (the depth
    alignment's two paths on a gone recording, with the PC's detector and pose) and the `pose_wait` table (the pose
    on the PC). *The cadence* keeps the GPU's time per step and *Why nothing waits for the GPU*, the reason the
    uploader's thread does not wait (the motion measures 99.4 % of the captures against 82 %).
  - `apps/low_flow/LOW_FLOW.md`: *The producers of poses compared*, which says itself it measures a pipeline since
    changed.
  - What stays: *The app at head* as the one app-wide table; every table of one pass, one model or the camera alone
    that is the reason for a choice still in the code (the view's passes, the advection, the grid, *Measured*, the
    staggered velocity, the workgroup shapes, the motion and the bridge, the confinements, the density's
    advection, the box, the light, the 4K density; the models, RVM, the masks and YOLO26n on the OAK4, the parity,
    the wiring; all of `MOTION.md` and the motion's own tables in TIMING.md; all of `OAK4.md`; WINDOW.md, which the render plan measures again).
  - With it: links to a deleted section, found by its anchor in the repository's `.md` files. One is known:
    `modules/flow/FLOW_PLAN.md` step E1 links `TIMING.md#the-particles-1` for the blobs' p95 it rests on, so that
    row's numbers move into E1's own text (a plan step states its problem).

## Rules it touches

- A document describes what is built; what is not built is in the plan: A1.
- Reasons sit in the package's document, history in the commit: A1.
