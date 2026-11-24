# The inference package's plan

What is not built in `modules/inference`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [INFERENCE.md](INFERENCE.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## A. Names

- A1. `StagingRing` (`preprocessing/staging_ring.py`) is renamed after what it is, a pool of staging buffers taken
  in turn (triple buffering), not a ring buffer; the name is decided at its go, and its module, `ImageUpload`'s use
  (`preprocessing/image_upload.py`) and INFERENCE.md change with it. Why: it holds `STAGING_COUNT` separate pinned
  buffers per key, takes the next with `slot = (slot + 1) % STAGING_COUNT` and waits for that buffer's copy event
  (`StagingRing.buffer`); a ring buffer is one block with a wrapping head **(seen)**. Check: the inference unit
  tests, an import of each app's main.

## Open points

- Device keypoints and the crop window. When the OAK4 runs the pose model on the device (ONE_MODEL or TWO_MODELS),
  `TrackerFrameSource.keypoint_window` fits the frame-normalized keypoints to a window rebuilt from its own copies of
  the crop's aspect and padding (`crop_aspect`, `crop_padding`) and a `frame_aspect` no app passes (always 1.0). With
  5:4 OAK4 frames the window would be off **(deduction)**; unused now, deep_flow and low_flow run DETECTOR. Proposal
  from the tracker scan: `CropExtractor` fits the frame-space keypoints to the window it already cuts (`_roi`), and
  the three tracker values go away (CLAUDE.md: settings connect the user and a component, not two components; fix a
  problem where it is made). Undecided: `Points2D` would then hold frame space before the crop and crop space after
  it, one feature with two meanings; settle how the device keypoints travel to the crop step first.

## The rules it touches

- `CLAUDE.md` Naming: name a concept after what it is in the domain, and use that one term everywhere it appears
