# The recording plan

What is next for recording and -sim, in order. How it works is in [RECORDING.md](RECORDING.md); the apps' move to
the recorder is in [the refactor's plan](../../REFACTOR_PLAN.md). **(deduction)** marks what is inferred, **(site
fact)** what was told, **(seen)** what is read in the code.

The recorder in the other apps is in their plans: [hd_trio's](../../apps/hd_trio/HD_TRIO_PLAN.md) A1,
[white_space's](../../apps/white_space/WHITE_SPACE_PLAN.md) A1.

## A. The player's drops

- **A1. Frames still waiting at a start are counted.** Problem: when one track of a camera ends shorter than its others,
  the others' last frames wait in `FrameHandOver` for a track that does not come. `FrameHandOver.start` clears them without
  adding to `_dropped`, at a loop and at a chunk end where the next chunk did not play beside the ending one **(seen)**.
  Where it did (`follow`), they are counted when that camera's next frame is complete **(seen)**. To do: such frames are
  counted, or do not occur.

## The rules it touches

- CLAUDE.md Concurrency: "A stage that drops an item shows the count to the user" (A1)
