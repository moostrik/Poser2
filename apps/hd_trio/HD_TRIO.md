# HD Trio

Three color OAK-D cameras, one player per camera, a show of stages narrated from Max, and per screen the player's
centered figure, RVM's mask and the 2D fluid. Each player's screen also answers the other players, as far as they
move alike (the similarity).

## Input

hd_trio's input is white_space's: the cameras' frames of one moment travel as one set, synced by the frames'
`CameraSync`, uploaded as one batch by a `BatchUploader`, and handed to perception with exactly those images
([INPUT_THREADS.md](../../modules/flow/INPUT_THREADS.md)). The tracker is `PerCamTracker`: one player per
camera. The camera's thread only hands its frames and tracklets over; every receiver works on its own thread.

The crops are two, cut by the crop step (`CropExtractor`) in one pass from the same images and boxes: the pose model's (padding in `pc.pose`) at its input
size (288 × 384), one antialiased resample from the camera frame rather than a larger crop the runner scales down
again, and the segmentation's (padding in `pc.segmentation`) at RVM's (768 × 1024), for the segmentation and the board. Both are 3:4, so they
cover one region, and the mask lines up with the pose's box (`SourceSpace.CROP`). Its motion is the 2D flow on the
centered mask.

The panel pins what all stages dropped over the last 10 s, and each stage's drops in its `Drops` row ([PANEL.md](../../modules/panel/PANEL.md#the-pinned-bar)).

## Recordings

The recordings are research data: their video and their poses are in one image, the image as the show sees it,
mirrored, as mp4 chunks any player plays. The OAK-D's warp bakes the mirror in
([RECORDING.md](../../modules/recording/RECORDING.md#what-is-recorded)), so every hd_trio recording, old and new, is
mirrored in the file and needs no flag read to match its poses. Each OAK-D straightens its frames on the device, in
perspective, so the recordings are straight as delivered and nothing straightens them again
([CAMERA.md](../../modules/camera/CAMERA.md#the-contract)).

The session's two recorders make one recording: the video recorder starts, cuts and stops the pose recorder
(`connect_recorders`), so a `pose_<chunk>.h5` is in the video's folder and holds the entries captured up to that
chunk's cut. An entry is the poses of one set of the three cameras, with each pose's own capture time; the cameras run
unsynced, so at a cut one pose of an entry can belong to the video chunk on the other side, at most one frame
**(deduction)**, which its capture time says. With the video recorder switched off the poses record alone, by the same
buttons; a video recorder that fails to start records no poses.

A recording holds the poses, and the tracklets with the device's detector or the PC detector on
(`Recorder.expect_tracks`); a replay plays the tracklets. The recordings of [version
1](../../modules/recording/RECORDING.md#the-versions) hold neither, so with them `-sim` finds the players with the PC
detector (`camera.replay` and `pc.person_detector_enabled` on, the detector on TensorRT; the settings files leave it off,
so such a replay plays no players until it is switched on). The replay hands the frames on as stored.

## The show

The show is a `Playlist` ([SEQUENCER.md](../../modules/sequencer/SEQUENCER.md)) of the states of `ShowState`, each
for its duration (`show_sequencer.py`); a state's value is its audio cue, sent on `/global/state`, so the Max patch
plays `state<value>.wav`. OUTRO is the show's last cue: the show ends on the playlist's last entry, at the end of its
time or on stop, so OUTRO stays last. The panel's start, stop and skip are requests the playlist carries out at the
render's next tick, so the show changes on the render's thread only. The show's start and stop are shared with the
session's, so the session's recorders run with the show and stop when it ends. `/global/progress`, the show's
progress through the playlist, is hd_trio's own message (`sound_extras.py`).

Each state composes the layers and sets the cross-camera response (`similarity_scale`): none while the player
learns the movement, rising in ENJOY, full in PLAY (`render_states.py`). The density fades faster the more the
player moves (`FADE_TIME_STILL`, `FADE_TIME_RANGE` in `render/hd_trio_render.py`).

## The intro figure

A white example figure plays over WHITE_POSE to ENJOY_IN: a recorded track, the same on every screen, on the
render's tick. It is recorded on site: armed on the panel, the next show records `record_track` from `record_start`
to `record_end`. The window is a range in show order, so leaving it also ends a recording when the show is stopped or
skipped. The intro's recorder is outside the session's shared start and stop, so it never starts the show, and it is
its arm is not saved, so a settings file saved during a take does not record the first show.
