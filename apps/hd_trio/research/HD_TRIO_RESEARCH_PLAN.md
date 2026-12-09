# hd_trio research recordings: plan

Goal: the hd_trio research recordings on HDgamma become recordings in today's layout, which the scientists watch in HD
player and read in their own tools. What is built is in [RESEARCH.md](RESEARCH.md). EEG and audio are not part of this
plan.

## Decided (Matthias, 2026-12-08)

- The originals are replaced only when Matthias is completely happy.
- The set: Movement v2, v3 and v4, into `C:\Developer\DATA\work\matthias\Movement\<version>\<recording>`.
- Keyframes stay at the encoder's default for every track.

## A. The set

1. **The scientists' feedback.** Problem: what the scientists need from the files and HD player is not known. Fix:
   they watch v2 UMU251227-1415, v3 UMU260428-1230 and v4 UMU261206-1420 in HD player with RESEARCH_DATA.md; their
   answers come into this plan: frame by frame or over time, and whether they measure with the masks.
2. **Check the conversion.** Problem: the converted set is not checked against the originals. Fix: when the run on
   HDgamma ends, the totals per version are compared with the originals, and the originals checked unchanged.
3. **The new v4 recordings.** Problem: v4 recordings keep arriving until about 14 December. Fix: after that the run
   goes once more; it skips what is converted.

## B. A recent ffmpeg

1. **Tests on the new ffmpeg.** Problem: the recording tests have not run on ffmpeg 9.1 on either machine. Fix: on
   HDgamma, after the conversion, `tools\ffmpeg_hold` goes back to `tools\ffmpeg` and the recording tests run; on iAAi
   the graphics drivers are updated (Intel UHD 770, NVIDIA RTX 4090) and the recording tests run again.

## C. Chunks

1. **Chunking out of the recorder.** Problem: hd_trio records without chunks, but the recorder and hd_trio's pose
   recorder still carry chunking. Fix: ask HD Trio and Video and Camera to remove it.

## D. HD player

1. **In and out markers.** Problem: a scientist cannot mark and loop a part of a recording. Fix: HD player sets the
   recording player's in and out markers (`PlayerSettings.in_out`, which playback already loops between): `i` / `o`
   set one at the current frame, Shift+`I` / Shift+`O` jump to one, and a clear button at the timeline's end, shown
   while a marker is set, clears both; the timeline draws two bracket handles with the range between lit, and dragging
   a handle moves it with the picture following frame by frame (the player's `scrub`). Opening is the `open` button
   only; the `o` key leaves it.
2. **Help and simple keys.** Problem: a scientist cannot see HD player's commands, toggles a track only with the
   mouse, and has more keys than needed. Fix: one command table that the keys read; `?` or a `?` button shows it over
   the picture and hides it again; `1` to `9` toggle the tracks in their checkbox order, the number shown on each
   checkbox and in the help; the arrows step one frame (left, right) and one second (down, up); Esc quits; the extra
   keys go (`q`, `,` `.` `[` `]`).

## Questions

- May HD player save the in and out markers as `in_out.json` in each recording's folder, as the recording player does,
  or keep them in its own app data?

## Checks

| Step | Check                                                                                            |
|------|--------------------------------------------------------------------------------------------------|
| A1   | the scientists' answers, written into this plan                                                  |
| A2   | totals per version against the originals; originals unchanged                                    |
| A3   | the new v4 recordings converted; totals again                                                    |
| B1   | recording tests pass on HDgamma and iAAi with ffmpeg 9.1                                         |
| D1   | on one recording: set, drag, clear and loop between the markers                                  |
| D2   | the help shows and hides by key and button and lists every command; each track toggles by number |

## Rules it touches

- Naming: "marker" for in and out, everywhere
- Settings: HD player writes `in_out` only on the user's own key or drag
- Docs: keys in RESEARCH_DATA.md; built work into RESEARCH.md and out of the plan
