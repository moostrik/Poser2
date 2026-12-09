# The video module's plan

What is to be built in `modules/video`: ffmpeg, the clips and streams it writes and reads, and the screen recorder
([VIDEO.md](VIDEO.md)).

## A. B-frames in recordings

Every recorded track seeks exactly, B-frames or not ([VIDEO.md](VIDEO.md#seeks)); the recorder's pictures still
have them.

1. Every picture track of a recording is written without B-frames: `picture_encode` adds `-bf 0` at every fidelity,
   the recorder's included; its docstring and `test_clip_hevc`'s
   `test_the_recorder_s_picture_keeps_its_codec_and_b_frames` follow. B-frames save a few percent of a file
   **(published figures, not measured on ours)**, and readers other than ours (OpenCV, QSV decoding) have known seek
   bugs with them; without them a color track has depth's layout, decode order equal to display order. Recordings
   made before keep their B-frames and read as they do now. The screen recorder (`master_encode`) and `ClipWriter`'s
   clips keep theirs: nothing seeks them with another track. Whether the iGPU's load and the file sizes stay
   acceptable shows in the next recording.
2. VIDEO.md's "Only the recorder's pictures have B-frames" and OAK4.md's "why is not settled" for depth with
   B-frames state what the seek check found and that no picture has B-frames. The diff goes to Video and Camera
   before a push.

## Rules this plan touches

- Mark anything not verified in code: **(site fact)**, **(deduction)** (A)
