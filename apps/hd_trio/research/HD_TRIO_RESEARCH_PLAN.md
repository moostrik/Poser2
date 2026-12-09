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

1. **The rest of the install.** Problem: ffmpeg before the 2026-12-07 build hangs in d3d12va on H.264 whose width or
   height is not a multiple of 16 (no frame, no error), which hd_trio's masks (804×1072) are; 18 recording tests fail on
   iAAi with the old build **(seen)**. The minimum build is in VIDEO.md and both converters read the new streamhash
   layout. Fix: the 2026-12-07 build replaces the old one on HDgamma (through B2's `install.bat`), and HD
   player's build is made again with it; iAAi's graphics drivers are updated to the current ones (Intel UHD 770, today
   32.0.101.7088 of 2026-06-17; NVIDIA RTX 4090, today 621.24), his word; then the recording tests run again. Check:
   recording tests pass on iAAi and HDgamma; both converters' tests pass on old and new ffmpeg; the masks play on
   iAAi's iGPU.
2. **ffmpeg inside the repository.** Problem: `scripts/install.bat` only checks that some ffmpeg is on the PATH and
   offers winget's Gyan.FFmpeg when none is; it never checks the version, so an old build passes, and the code runs
   whatever `ffmpeg` the PATH finds (`modules/video/process.py`, `FFMPEG`/`FFPROBE`) **(seen)**. Each PC can so run
   another build than the one tested, and installing one in Program Files needs an admin step. Fix (his word
   2026-12-09): `install.bat` downloads the latest gyan.dev git full build from its own address
   (`https://www.gyan.dev/ffmpeg/builds/ffmpeg-git-full.7z`), checks it against the `.sha256` gyan.dev publishes beside
   it, and unpacks it (the git builds come as .7z only; Windows 11's own `tar` should read it, to check
   **(deduction)**) into `tools\ffmpeg\` in the Poser2 folder, kept out of git (about 200 MB); a run of `install.bat`
   brings it up to date; a build older than VIDEO.md's minimum (2026-12-07) is refused. `modules/video` runs
   `tools\ffmpeg\bin` first and the PATH as fallback (Linux, a missing copy), logging once which one and its version;
   `build_hd_player.bat` copies from it and smile's `install.bat` does as the main one; README's install line says so.
   HDgamma's ffmpeg then comes from `install.bat`, not from B1's admin step. Video and Camera (owner of `modules/video`)
   is told. Check: a fresh `install.bat` gets the latest build; `modules/video` logs `tools\ffmpeg`; with the folder
   gone it logs the PATH; video and recording tests pass.

## C. HD player

1. **Open starts where the last recording was.** Problem: HD player's open button starts its folder dialog in the same
   place every time, so a scientist clicks through DATA\work\matthias\Movement\<version> again for each recording. Fix
   (his word): HD player remembers the last recording it opened, in a small file in the user's own app data
   (%LOCALAPPDATA%\HD player\last_recording.txt; HD player has no settings, and the build folder is replaced at each
   build); the open button's dialog starts in that recording's parent folder (its version folder), with the recording
   selected where Tk allows it. A recording given on the command line counts as opened too. A missing or unreadable
   file, or a folder that is gone, falls back to today's start folder, logged once. Built on iAAi (his word
   2026-12-09); then the build ([RESEARCH.md](RESEARCH.md#the-build)) is made again on HDgamma. Check: open a
   recording, close, start again: the dialog starts in its version folder; with the file deleted, it starts as today.

## D. Tests

1. **test_stream_writer.** Problem: 4 tests in `modules/video/tests/test_stream_writer.py` fail; the test writes
   `track.mkv` **(seen)**. Fix: the test writes `.mp4`, a one-line change; waits for his word.

## E. Chunks

1. **Chunking out of the recorder.** Problem: hd_trio records without chunks now, but the recorder and hd_trio's pose
   recorder still carry chunking. Fix: ask HD Trio and Video and Camera to remove it.

## Checks

| Step | Check                                                                                                    |
|------|----------------------------------------------------------------------------------------------------------|
| A1   | the scientists' feedback, written into this plan                                                         |
| A2   | totals per version against the originals; originals unchanged                                            |
| A3   | the new v4 recordings converted; totals again                                                            |
| B1   | recording tests on iAAi and HDgamma; converter tests on old and new ffmpeg; masks on iAAi's iGPU         |
| B2   | fresh install gets the latest build; `modules/video` logs which ffmpeg; video and recording tests pass  |
| C1   | the dialog starts in the last recording's version folder; with the file deleted, as today                |
| D1   | the stream writer tests pass                                                                             |
