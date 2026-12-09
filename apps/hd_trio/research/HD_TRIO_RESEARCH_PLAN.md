# hd_trio research recordings: plan

Goal: the hd_trio research recordings on HDgamma become recordings in today's layout, which the scientists watch in HD
player and read in their own tools. What is built is in [RESEARCH.md](RESEARCH.md). EEG and audio are not part of this
plan; a converted recording carries what they need to be added later.

**(seen)** marks what was read on HDgamma or in the code, **(deduction)** what is inferred.

## Decided (Matthias, 2026-12-08)

- The originals are replaced only when Matthias is completely happy.
- The set: Movement v2, v3 and v4, into `C:\Developer\DATA\work\matthias\Movement\<version>\<recording>`.
- Keyframes stay at the encoder's default for every track.

## A. Run

1. **The scientists' feedback.** Problem: what the scientists need from the files and HD player is not known yet. Fix:
   they watch the three converted recordings (v2 UMU251227-1415, v3 UMU260428-1230, v4 UMU261206-1420) in HD player and
   read the files with RESEARCH_DATA.md; their feedback comes into this plan, including whether they look frame by
   frame or only over time, and whether they only look at the masks or measure with them (the masks' quality sets most
   of the set's size).
2. **Convert the set.** Problem: the rest are still in the old layout. Fix: the conversion and the offline pass run over
   all of v2, v3 and v4 on HDgamma (Matthias was happy with the three; the scientists' feedback is not waited for);
   running now, ends about 16:35 on 2026-12-09 **(site fact)**; then the totals per version are checked against the
   originals, and the originals checked unchanged.
3. **The new v4 recordings.** Problem: new v4 recordings arrive until about 14 December. Fix: after that date the run
   goes once more; it skips the recordings already converted.

## B. A recent ffmpeg

1. **The rest of the install.** Problem: gyan.dev's ffmpeg of 2025-08-25 hangs in d3d12va on H.264 whose width or
   height is not a multiple of 16 (no frame, no error), which hd_trio's masks (804×1072) are; 18 recording tests fail on
   iAAi with it **(seen)**. The repository brings its own ffmpeg, the 9.1 release or later (VIDEO.md). Fix: on HDgamma,
   after the conversion, a pull and a run of `scripts\install.bat` put the latest release in `tools\ffmpeg`, and HD
   player's build
   ([RESEARCH.md](RESEARCH.md#the-build)) is made again with it, which also brings its open dialog's last recording;
   iAAi's graphics drivers are updated to the current ones (Intel UHD 770, today 32.0.101.7088 of 2026-06-17; NVIDIA
   RTX 4090, today 621.24), his word; then the recording tests run again. Check: recording tests pass on iAAi and
   HDgamma; both converters' tests pass on old and new ffmpeg; the masks play on iAAi's iGPU; HD player's build starts
   its open dialog in the last recording's version folder.

## C. Chunks

1. **Chunking out of the recorder.** Problem: hd_trio records without chunks now, but the recorder and hd_trio's pose
   recorder still carry chunking. Fix: ask HD Trio and Video and Camera to remove it.

## D. HD player

1. **In and out points on the timeline.** Problem: a scientist cannot mark and loop a part of a recording. Fix (his
   ask, as Premiere, Resolve and Avid do it): HD player sets the recording player's in and out markers, which exist
   (`PlayerSettings.in_out`, fractions of the length, kept per recording in `in_out.json` in its folder; playback
   already loops between them, RECORDING.md) **(seen)**: `I` / `O` set in / out at the current frame, Alt+`I` /
   Alt+`O` clear one, `X` clears both, Shift+`I` / Shift+`O` jump to it; the timeline draws them as two bracket
   handles with the range between lit; dragging a handle moves it and the picture follows it frame by frame (the
   player's `scrub`); the frame buttons and arrows step anywhere. RESEARCH_DATA.md gets the keys. Whether the markers'
   `in_out.json` may be written into the scientists' recording folders is a question for Matthias.
2. **Help and track keys.** Problem: a scientist cannot see which keys and buttons HD player has, and turns a track on
   or off only with the mouse. Fix: one table of HD player's commands (key, button, what it does) that the key
   handling reads; F1, `?` or `h`, or a small `?` button in the top row, shows it over the picture, semi-transparent,
   drawn from that table, and the same again hides it. Each track's checkbox gets a capital letter (Shift+letter),
   picked from its name, unique within the recording and never `I`, `O` or `X` (D1's Shift keys); the letter shows on
   the checkbox label and in the help.

## Checks

| Step | Check                                                                                                    |
|------|----------------------------------------------------------------------------------------------------------|
| A1   | the scientists' feedback, written into this plan                                                         |
| A2   | totals per version against the originals; originals unchanged                                            |
| A3   | the new v4 recordings converted; totals again                                                            |
| B1   | recording tests on iAAi and HDgamma; converter tests on old and new ffmpeg; masks on iAAi's iGPU         |
| D1   | on one recording: set, drag, clear and loop between the markers                                          |
| D2   | the help shows and hides by key and button and lists every command; each track toggles by its letter     |
