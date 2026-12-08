# The video module's plan

What is to be built in `modules/video`: ffmpeg, the clips and streams it writes and reads, and the screen recorder
([VIDEO.md](VIDEO.md)).

## A. Seeks on B-frames

`StreamReader` owns where a read starts. On a stream whose timescale is 1 / fps, at a rate where half a frame is not
a whole number of microseconds (23 fps), its seek lands one frame early, B-frames or not; every recorded track seeks
exactly, on the CPU and the iGPU ([VIDEO.md](VIDEO.md#seeks)). Only the hd_trio research converter writes that
timescale (`join_clips`). A reader that lands early hands frame k − 1 as k for the rest of its range, so after a jump
its color is one frame before its captures and poses until the next chunk **(deduction from the code)**.

1. The reader writes its seek rounded up to the next microsecond (`StreamReader._open`), so ffmpeg's cut can no
   longer take it below k − 0.5 frames on any timescale. `SeekTest` gets a file at a timescale of 1 / 23, seeking to
   frames where 2k − 1 is and is not a multiple of the rate.
2. VIDEO.md's "with them depth's frames came out in the wrong order" and OAK4.md's "why is not settled" for depth
   with B-frames are replaced by what the seek check found. The diff goes to Video and Camera before a push.

Question: does the recorder's color keep its B-frames? Recommended: keep them; every recorded track seeks exactly
with them, and the converter's timescale, not B-frames, is the fault.

## Rules this plan touches

- Mark anything not verified in code: **(site fact)**, **(deduction)** (A)
