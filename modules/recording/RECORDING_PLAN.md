# The recording plan

What is next for recording and -sim, in order. How it works is in [RECORDING.md](RECORDING.md); the apps' move to
the recorder is in [the refactor's plan](../../REFACTOR_PLAN.md). **(deduction)** marks what is inferred, **(site
fact)** what was told, **(seen)** what is read in the code.

The recorder in the other apps is in their plans: [hd_trio's](../../apps/hd_trio/HD_TRIO_PLAN.md) A1,
[white_space's](../../apps/white_space/WHITE_SPACE_PLAN.md) A1.

## A. The player keeps time

Written 2026-12-01 at 4b3c3fe4, Matthias' go the same day. **(measured)** is from that day's probes: deep_flow `-sim` replay
on `20261201-160724_DeepMeasurement`, two runs with a seek to 0.93 and a loop in each 10 to 12 s, and the player alone.

- **A1. A seek hands out each frame once.** Problem: `StreamReader._load` seeks with `-ss` half a frame early and no
  `-fps_mode` **(seen)**, and ffmpeg's constant-rate rawvideo output then repeats the first frame: a seek to 2899 gave 101
  frames, the first twice, instead of 100 **(measured)**. `_play_frames` counts from `start_frame` **(seen)**, so every frame
  after the first carries the next frame's number, and the last becomes 2999, past chunk 0's 0 to 2998. That one has no
  metadata, readings or stamp, the tilt correction falls back to the bare lens, and the view shows 79.36° for one frame
  (1 of 502; the file holds 2999 packets, 20 ms apart) **(measured)**. After every seek or in marker inside a chunk, each
  image carries the next frame's tilt, poses, tracklets and stamp, 20 ms off, until the chunk ends **(deduction)**.

  To do: `-fps_mode passthrough` in the reader's ffmpeg args; with it the same seek gave 100 frames, none twice
  **(measured, color only)**.

  Test: `test_stream_reader`: a seek into a recorded chunk gives each frame once, numbered as in the file, for color, depth
  and confidence, and the same for an old clip. Run, `-sim`, on his go: the same seek at the chunk change, with no frame
  without metadata and the view's field steady.
- **A2. A frame's wait follows the clock.** Problem: a reader asks its frame's moment once and then waits it out
  (`StreamReader._play_frames`). The next chunk's readers take their first frame's moment as soon as they play, up to a
  minute ahead; a catch-up after that moves the origin, not their wait **(seen)**. Chunk 1's first frame then goes out
  before chunk 0's last, which are dropped as older: 25 ms gave 2 dropped, 45 ms 3, 65 ms 4, 0 ms none **(measured)**.
  Every start and seek has catch-ups of 110 to 220 ms in all, before or after that first read, so it is a race **(measured)**.
  The two drops of 16:18:41 and 16:18:43 are one chunk change: the second's warning waited for the 2.24 s of topic B
  **(deduction)**. A loop starts the hand-over anew, so it drops nothing by this. To do: after the wait the reader asks the
  moment again and waits on while it lies ahead; `next_time` is the last moment it went out at. No lock is held while it waits.

  Test: `test_stream_reader`: a schedule moved 45 ms during the wait, the frame goes out at the moved moment, and a stop ends
  the wait. `test_player`: two chunks, the clock moved by 25, 45 and 65 ms while chunk 1 waits: no drop, capture order.
- **A3. A reader is loaded when its first frame is in.** Problem: `is_loaded` is true once ffmpeg has started, and the
  clock starts then, 85 to 220 ms before the first frame comes out of the decoder; the readers catch up one after the
  other **(seen, measured)**. To do: the load reads the first frame on the load's own thread, and the play takes it first.
  A stop during the load ends the decoder, which ends that read; the load's thread closes the pipe.

  Test: `test_stream_reader`: not loaded before the first frame, which comes first in the play; a stop while the decoder
  gives none. Run, `-sim`, 80 s: the seek-and-loop probe, 6 loops: no catch-up at a start, seek or loop.
- **A4. A failed load is skipped.** Problem: a reader whose load failed is never loaded, and the player waits for it
  forever **(seen)**. To do: a load that fails is ended, not waited for: logged, and that track of the chunk does not play
  (`tracks` without it, so no frame waits for it). A chunk without a color reader is skipped, the markers' next one loads;
  when none can play, the player stops and says so once.

  Test: `test_stream_reader`: a file that cannot be opened. `test_player`: a chunk that fails is skipped.
- **A5. A fed frame is sent and stamped at its capture.** Problem: the player hands a frame over at its capture plus
  `video_latency`, as a replay needs, also to a device that adds its own latency, and the OAK4's `ClipInput.send` stamps it
  with that send **(seen)**. The recorded capture is steady, 20.00 ms with a spread of 0.01, but the arrival it is sent at
  has a spread of 0.89 and ranges 12.0 to 28.2 ms; the new recording's stamps spread 1.45, from 9.6 to 28.8. The source's
  arrival explains 35 % of that variance, its capture none; the rest, 1.16 ms, is our own hand-over **(measured, from the two
  recordings' 3098 paired frames)**. The player's wait is not it: in a replay a frame goes out 0.8 ms after its moment
  at the median, 1.9 at p99 **(measured)**; what the fed run adds was not measured. To do:
  - The player plays the recording, the latency is the camera's. `PlayClock.moment` is the frame's capture, without its
    `video_latency`, so `FrameHandOver` hands every frame over at its capture, whoever listens.
  - `replay.Camera`, the stand-in for a camera, holds each frame back by its recorded `video_latency` before its
    callbacks: it goes out at its capture plus that, no sooner than the frame before it, a depth with its video; one
    without a recorded latency at once. It waits on the thread the recorded tracklets have (`_queue_recorded`,
    `_send_recorded`), its arrival, rates and tilt set as it goes out, its chunk's info taken as it comes in. A jump
    clears the waiting frames and their last moment, as it does the tracklets.
  - A fed camera gets its frames at their captures, 20 ms apart, and adds its own latency; a fed frame is 27 ms sooner.
    The OAK4's `ClipInput` takes the open's `clock_offset` and stamps the frame with its capture, `clip.timestamp` less that
    offset, its send where there is none; the OAK-D's stamps with the capture already. OAK4.md's reason for the send, the
    recorded latency in every latency, is gone with it: its lines and RECORDING.md's *Playback* follow. `SentClip.sent`
    stays the send: the frame timeout counts from it.

  No app changes its wiring.

  Test: `test_play_clock` (the moment is the capture), the replay's `test_camera` (a frame goes out its recorded latency
  after its capture, in capture order also where a later frame's latency is the shorter, and a jump clears the waiting
  frames), `test_clip_input` (the stamp is the capture on
  depthai's clock through the offset, and after a catch-up it still rises). Run, 60 s, on his go: deep_flow fed
  `archive/20261130-170746_DeepMeasurement`, recorded: the capture intervals are the source's to 0.1 ms, `video_latency`
  about as now (10.5 ms, counted from the capture), no more drops than now. Then the remake, as the saved recording's stamps are
  the uneven ones: deep_flow feeds `archive/20261130-170746_DeepMeasurement` into the OAK4 again and records it. The new
  recording replaces `20261201-160724_DeepMeasurement`, which moves to `archive/` and is not deleted.

## B. Reading a chunk's metadata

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

- CLAUDE.md Time: "A thread that waits for a moment waits on a `utils.Waker`" (A2, A5)
- CLAUDE.md Time: "Downstream of the camera, take time from the frame or the tick instead of reading a clock" (A5)
- CLAUDE.md Composition and wiring: "Fix a problem where it is made, not where it shows" (A1 to A5, B1)
- CLAUDE.md Composition and wiring: "Clean up in an explicit stop or teardown, never in `__del__`" (A3, A4)
- CLAUDE.md Data pipeline: "A stage hands on its items in capture order" (A1, A2, A5)
- CLAUDE.md Data pipeline: "A stage inside it has its own thread only when it blocks or would hold up the others" (A3)
- CLAUDE.md Concurrency: "A stage that drops an item shows the count to the user" (A2)
- CLAUDE.md Performance: "Prefer the design with the lower latency, measured in the context of the app" (A3, A5)
- CLAUDE.md Error handling: "Log exceptions with context; never fail silently" (A4, B1)
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones" (B1)
- CLAUDE.md API evolution: "Update all affected call sites in the same change" (A5)
- CLAUDE.md Running code: "Run a test of the app or a GPU harness only on the user's go, and only what the plan names" (A1, A3, A5, B1)
- CLAUDE.md Plans and commits: "A plan step that is checked by a run or a test is one commit" (A1 to A5, B1)
- camera.md: "Stamp a frame or tracklet message once, where the backend hands it over, with its moment of capture where the device reports one, else its arrival" (A5)
- camera.md: "The parts of one capture carry one stamp" (A5)
