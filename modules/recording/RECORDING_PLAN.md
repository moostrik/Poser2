# The recording plan

What is next for recording and -sim, in order. How it works is in [RECORDING.md](RECORDING.md); the apps' move to
the recorder is in [the refactor's plan](../../REFACTOR_PLAN.md). **(deduction)** marks what is inferred, **(site
fact)** what was told, **(seen)** what is read in the code.

The recorder in the other apps is in their plans: [hd_trio's](../../apps/hd_trio/HD_TRIO_PLAN.md) A1,
[white_space's](../../apps/white_space/WHITE_SPACE_PLAN.md) A1.

## B. Reading a chunk's metadata

Written 2026-12-01 at 4b3c3fe4, Matthias' go the same day. **(measured)** is from that day's probes: deep_flow `-sim` replay
on `archive/20261201-160724_DeepMeasurement`, two runs with a seek to 0.93 and a loop in each 10 to 12 s, and the player alone.

- **B1. A chunk's metadata is read from the file itself.** Problem: at every load
  `ChunkReaders._read_metadata` starts an ffmpeg on the player's thread and waits for it without a limit (`chunk._run`,
  `communicate()`); only the newest chunk's metadata is kept, so a loop over two chunks reads both again **(seen)**.
  - The stall: in run 2 that ffmpeg once never began: one thread, 0 s of CPU, waiting in the kernel. The player's thread
    then reads no message and updates no playhead, while the readers play on. With that ffmpeg ended, the player went on
    at once **(measured)**. Run 1 stood still at the same place, in the `_load` after a loop's `_start`, and the app did
    not end: `Player.stop` waits for that thread **(seen)**; that it was the same ffmpeg, and in the stuck runs of 16:19
    and 16:20, is **(deduction)**.
  - The late loads: four of six loads at the chunk change in one run took 2.24 s, longer than chunk 1 plays, so the loop
    came 0.4 s late **(measured)**; the others took 0.1 s.
  - The hang is not explained: why Windows holds the process is not known. It was only seen right as a chunk's decoders
    end, never at a start **(deduction: its start waits on their end)**.

  What the read can be without that process:
  - The decoder's own ffmpeg can write the attachment and the frames in one run, also after a seek **(measured)**, but the
    decoder needs the metadata before it starts: the frames it seeks to (`_range`), the tracks the chunk holds, the depth's
    step; and `PlayClock` needs it before the play **(seen)**.
  - ffmpeg writes the attachment before the frames, from byte 1 KB on. Read from the file in Python it takes 0.2 to 0.8 ms,
    for up to 2.8 MB (3000 lines), files cached **(measured, the three `.mkv` in the apps' recordings)**; of
    `0_001.mkv` it is byte for byte what ffmpeg dumps **(measured)**. So nothing is started, and nothing can hang on a
    decoder's end.

  To do:
  - `read_attachment(path)` (`modules/video/matroska.py`): the `.mkv`'s elements from the start to the attachment's bytes,
    None at the first cluster or the file's end. `metadata_text` reads with it; `_run` is left to the merge.
  - `ChunkReaders` reads its metadata that way, on the player's thread as now. `known` stays: a seek or a scrub in the same
    chunk and a loop over one chunk take its metadata without a read, its parsed lines with it **(seen)**.
  - A chunk of an unknown version is refused as now, logged. One that cannot be read (`OSError`) is too: today ffmpeg's
    error is logged and its readers are loaded without metadata **(seen)**.
  - RECORDING.md's *Playback* follows.

  The load's own ffprobe and decoders stay processes, on the readers' load threads: if Windows holds one of those too
  **(deduction: it may)**, the load is late, but the player's thread is not held by it. The folder's ffprobe stays on the
  player's thread; it runs before the old folder's decoders are stopped **(seen)**.

  Test: `test_matroska`: the attachment of a chunk the recorder made, none in a file without, a file cut short.
  `test_player`: a chunk change and a loop start no process for metadata. Run, `-sim`, 80 s, on his go: the
  seek-and-loop probe, 6 loops: no pass of the player's thread over 50 ms after the open, the loop on time, the app ends.

## The rules it touches

- CLAUDE.md Composition and wiring: "Fix a problem where it is made, not where it shows" (B1)
- CLAUDE.md Error handling: "Log exceptions with context; never fail silently" (B1)
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones" (B1)
- CLAUDE.md Running code: "Run a test of the app or a GPU harness only on the user's go, and only what the plan names" (B1)
- CLAUDE.md Plans and commits: "A plan step that is checked by a run or a test is one commit" (B1)
