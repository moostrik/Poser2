# hd_trio research recordings: plan

Goal: the hd_trio research recordings on HDgamma become recordings in today's layout, which the scientists watch in HD
player and read in their own tools. What is built is in [RESEARCH.md](RESEARCH.md). EEG and audio are not part of this
plan.

## Decided (Matthias, 2026-12-08)

- The originals are replaced only when Matthias is completely happy.
- The set: Movement v2, v3 and v4, into `C:\Developer\DATA\work\matthias\Movement\<version>\<recording>`.
- Keyframes stay at the encoder's default for every track.
- HD player does not save the in and out markers, for now (2026-12-09).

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

## C. HD player

1. **In and out markers.** Problem: a scientist cannot mark and loop a part of a recording. Fix: HD player sets the
   recording player's in and out markers (`PlayerSettings.in_out`, which playback already loops between): `i` / `o`
   set one at the current frame, Shift+`I` / Shift+`O` jump to one; the timeline draws two bracket handles with the
   range between lit, and dragging a handle moves it with the picture following frame by frame (the player's
   `scrub`); dragging it to the start or end undoes it (no clear key). The markers are not saved: the recording player
   gets an init setting that turns its reading and writing of `in_out.json` off (on by default, as today), and HD
   player turns it off.
2. **Help and keys.** Problem: a scientist cannot see HD player's commands, toggles a track only with the mouse, and
   the keys have grown doubles. Fix: one command table that the keys read, one key per command: space play/pause,
   ←/→ one frame, ↓/↑ one second, `i`/`o`, Shift+`I`/`O`, `1`-`9` the tracks in checkbox order (the number shown on
   the checkbox), `?` help (also a `?` button) over the picture, drawn from the table. The other keys go (`o` open,
   `,` `.` `[` `]`, `h`, `q`, Esc); the open button opens, the window's close button quits. RESEARCH_DATA.md's key
   table follows.

## Checks

| Step | Check                                                                                            |
|------|--------------------------------------------------------------------------------------------------|
| A1   | the scientists' answers, written into this plan                                                  |
| A2   | totals per version against the originals; originals unchanged                                    |
| A3   | the new v4 recordings converted; totals again                                                    |
| B1   | recording tests pass on HDgamma and iAAi with ffmpeg 9.1                                         |
| C1   | on one recording: set, jump to, drag, undo and loop between the markers; no `in_out.json` written                         |
| C2   | the help shows and hides by key and button and lists every command; each track toggles by its number; no other key acts |

## Rules it touches

- Naming: "marker" for in and out, everywhere
- Settings: HD player writes `in_out` only on the user's own key or drag; the new setting is `Field.INIT`
- Docs: keys in RESEARCH_DATA.md; built work into RESEARCH.md and out of the plan
