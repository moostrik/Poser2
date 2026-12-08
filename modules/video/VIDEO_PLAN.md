# The video module's plan

What is to be built in `modules/video`: ffmpeg, the clips and streams it writes and reads, and the screen recorder
([VIDEO.md](VIDEO.md)).

## A. Seeks on B-frames

`StreamReader` owns where a read starts: it seeks with `-ss (start_frame - 0.5) / fps` and then counts frames
(`StreamReader._open`). On hd_trio's converted research color (H.264, B-frames) a seek came back one frame early at
frames 1, 2, 3, 231, 300 and 691, and exact at 748; a read from the start, and masks and poses, were exact
**(measured on HDgamma)**. A reader that lands early hands frame k − 1 as k for the rest of its range, so after a
jump its color is one frame before its captures, depth, masks and poses until the next chunk; a chunk read from its
first frame is exact **(deduction from the code)**. A jump is a start inside a chunk: the player's start or loop,
and a `-sim` run from its `in_out`.

What the code and our files show today:

- `ffmpeg` adds the file's `start_time` to an input `-ss` itself, unless `-seek_timestamp` is given, and an edit
  list shifts video so its first shown frame is at 0 **(ffmpeg's source)**.
- The live recordings on iAAi start their first shown frame at 0, with `start_time` 0 and negative decode stamps:
  deep_flow HEVC color holds 3 B-frames, low_flow, hd_trio, smile and white_space H.264 color 1; depth, confidence
  and masks none **(read with ffprobe, 2026-12-08)**.
- `SeekTest` checks pictures after a seek, each holding its number, on a recorder color with B-frames and a CPU
  H.264 clip; both pass **(the test)**. On deep_flow's DeepMeasurement every seek landed on its frame in color,
  depth and confidence, with 1 s keyframes and with the encoder's default **(measured by the Fluid3D thread,
  2026-12-08)**.
- The cause is the converter's timescale of 1/fps with ffmpeg's rounding **(deduction from ffmpeg's source, every
  measured frame fits it)**: ffmpeg cuts `-ss` to whole microseconds, so (k − 0.5) / 23 s becomes a hair under
  k − 0.5 ticks, its offset rounds to k − 1 ticks, and frame k − 1 passes the cut at pts 0. Only where 23 divides
  2k − 1 is the microsecond value exact and the seek right: 748 (2 · 748 − 1 = 23 · 65), and none of the six that
  came back early. The live files' timescale is fine enough that half a frame survives the rounding.

1. A seek check, `scripts/seek_check.py`: for each picture track of a recording it seeks to frames before, on and
   after keyframes, and finds the frame of a read from the start, by the same decoder, whose picture matches; it
   reports the offset per seek, so a match is judged on pictures, never on numbers. It runs on one recording of each
   app on iAAi (live and `_v2`), on the decoders each app uses (CPU, iGPU), and on a file of the converter's layout
   (timescale 1/fps), with each file's timescale beside it; on that file it seeks where 2k − 1 is and is not a
   multiple of the rate, which checks the cause above. Results go in a table in VIDEO.md's Streams section, as they
   come.
2. The reader writes its seek rounded up to the next microsecond (`StreamReader._open`), so ffmpeg's cut can no
   longer take it below k − 0.5 frames on any timescale. `SeekTest` gets a file at a timescale of 1/fps, seeking to
   frames where 2k − 1 is and is not a multiple of the rate.
3. VIDEO.md and OAK4.md state what A1 found: VIDEO.md's "depth's frames came out in the wrong order" and OAK4.md's
   "why is not settled" for depth with B-frames are replaced by the cause, or kept as open where A1 does not find
   it. The diff goes to Video and Camera before a push.

Question: until A1 is done, does the recorder's color stay with B-frames (smaller files, the iGPU's load unchanged),
or go to `-bf 0` like depth (every seek exact, larger files)? Recommended: keep it, as the live files' layout
passes `SeekTest`, and decide on A1's table.

## Rules this plan touches

- A script sits in a `scripts/` folder: the repo's, or its app's when only that app uses it (A1)
- Mark anything not verified in code: **(site fact)**, **(deduction)** (A, A3)
- Put measured numbers in tables, and name the configuration they assume (A1)
