# HD Trio

Three color OAK-D cameras, one player per camera, a sequencer of states narrated from Max, and per screen the player's
centered figure, RVM's mask and the 2D fluid. Each player's screen also answers the other players, as far as they
move alike (the similarity).

## Input

hd_trio's input is white_space's: the cameras' frames of one moment travel as one set, synced by the frames'
`CameraSync`, uploaded as one batch by a `BatchUploader`, and handed to perception with exactly those images
([INPUT_THREADS.md](../../modules/flow/INPUT_THREADS.md)). The camera's thread only hands its frames over; every
receiver works on its own thread.

The PC finds the players; the OAK-D runs no model (`ModelPipeline.OFF`), so one device decides a player. The person
detector (YOLO26n, its engine built for the three cameras' batch) looks at each uploaded image, an OC-SORT tracker
per camera tracks what it finds, and the player selector (`PlayerSelector`) picks one player per camera from those tracklets,
which come back through the uploader, straightened as the images are. Each model takes its turn by its runner's
`interval` (each model's `runner` group in `perception`): the person detector and the segmentation every frame, the segmentation
because its mask is on screen and RVM carries memory from frame to frame, and the pose every other frame, carried to
the render's tick by the lerp stage.

The pose stages are low_flow's ([POSE.md](../../modules/pose/POSE.md)): SMOOTH estimates the points once, in the image, and
LERP carries them to each tick's own time by dead reckoning (`step` MEASURED, so no render rate is needed). The window correlation reads the SMOOTH window; its result is held and
bridged by the sticky filler in SMOOTH, and eased to the tick by a spring follower in LERP
(`pose.lerp.similarity_follower`).

The crops are two, cut by the crop step (`CropStep`) in one pass from the same images and boxes: the pose model's (padding in `perception.pose_detector`) at its input
size (288 × 384), one antialiased resample from the camera frame rather than a larger crop the runner scales down
again, and the segmentation's (padding in `perception.person_segmenter`) at RVM's size for the cameras' rows (`segmentation.crop_size`), for the segmentation and the render. Both are 3:4, so they
cover one region.

The render reads the perception frame join: per camera one frame a capture, its image with the crop, the mask and the
pose made from it, so what is on screen is one capture. The view is cut from that image at the lerp pose's
box; the mask is placed at the box its crop was cut at, so it lines up with the image whatever box the model had. A
mask that did not run keeps the last.

The panel pins what all stages dropped over the last 10 s, and each stage's drops in its `Drops` row ([PANEL.md](../../modules/panel/PANEL.md#the-pinned-bar)).

## The flow and the render

Each camera runs the modules' 2D flow ([FLOW.md](../../modules/flow/FLOW.md)) after its own view and color stages, the
chain low_flow runs: the view, the color, the motion on the view's image, gated by its mask, the bridge and one fluid
per screen. The view (`render/layers/view/`)
is a `StageLayer` as low_flow's, with its parts: `ViewWindow`, the window that follows the player's pose points in the
image (`ImagePoints2D`: pinned point, torso size and turn, with no box) or a fixed window; `ViewCrop`, the camera image cut at it; `ViewMask`, RVM's mask, taken from
the perception frame, placed at it, 0 around its box, as low_flow's. Every perception frame since the last tick runs
through the chain, each camera's oldest first (`_run_perception_frames`): its image into GL, the view, the color, the
motion and the bridge, a later frame of one tick with `same_tick`; the fluid steps once a tick. The view's window is
placed from the player's pose at the frame's capture time, the LERP crossing read there (`PosePipeline.pose_at`), so
the window, the image, the mask and the center pose's lines are of one moment; the motion and the bridge take the mask
beside the image. With `freeze_frame` only the view and the color run, on the last frame. The color stage (`TrackColorLayer`,
`render/layers/color/`) is hd_trio's color system. Its part `Foreground` takes the view's image, as low_flow's color
stage does, grades it, cuts it in bands and colorizes it toward the player's color, the view's mask as its alpha
(straight), so its color and its edge come from one picture; the silhouette takes it. Its other output is the density's
color, the camera's player's color, one texel it fills again when the color changes, which the bridge takes, so each
player's fluid has the player's flat color. It runs on every frame, after the view, before the silhouette that reads it,
and makes its foreground once per view; its settings are `flow.color`. The three players' colors, one per camera
(`player_0`..`player_2`), are on that card: the silhouette, the center pose and the pose monitor's per-player plots take
them from it too, and the pose monitor's lines with their `player_color` on, else their own `color`. The flow's
settings, one for all three screens, are the `flow` tab, with presets of their own (`data/presets/FlowSettings/`), in the chain's
order: the view, the color, the motion, the bridge, the fluid, and the LUT the final picture is drawn through.

The render's layers are its chain (`render/chain.py`), in the stages' order. Window 0 is the operator's: its
viewports ([RENDER.md](../../modules/render/RENDER.md#viewports)) are its rows, each camera a column, and show the
monitors named by `Monitor`: the perception monitor with the cameras' readings, each flow stage's two, the final
picture's layers on the view, the final picture, the time series and the pose monitor, drawn on the centered view, with the motion time.
The final picture's layers on the view
are the center pose and the silhouette, which takes the color stage's foreground and the other cameras' view masks;
they are render layers with their settings in the render tab (`render.view_pose`, `render.silhouette`), and their
monitors have none. They run every tick in the chain, the silhouette after every camera's color, since the final
picture composes them whether a viewport shows them or not. Windows 1–3 each
draw their camera's final picture, a compositor of the fluid, the silhouette, the center pose and the intro pose that the
sequencer's states compose, drawn over each other by alpha, the fluid and the silhouette as premultiplied (their color
times their alpha), and through the flow tab's LUT. `freeze_frame` holds
the board; every loop of a `-sim` recording starts the flow from rest.

## Recordings

The recordings are research data: their video and their poses are in one image, the image as the final picture has it,
mirrored, as mp4 files any player plays, one per camera and track from start to stop: the app hands its recorder no
chunks. The OAK-D's warp bakes the mirror in
([RECORDING.md](../../modules/recording/RECORDING.md#what-is-recorded)), so every hd_trio recording, old and new, is
mirrored in the file and needs no flag read to match its poses. Each OAK-D straightens its frames on the device, in
perspective, so the recordings are straight as delivered and nothing straightens them again
([CAMERA.md](../../modules/camera/CAMERA.md#the-contract)).

The session's two recorders make one recording: the video recorder starts and stops the pose recorder
(`connect_recorders`, `session.py`), so `pose_000.h5` is in the video's folder and holds the recording's entries. An
entry is the poses of one set of the three cameras, with each pose's own capture time. A video recorder that fails to
start records no poses. The pose recorder's own start records
the poses alone.

A recording holds per camera the video, the poses, the camera's tracklets as the tracker hands them on, each named
with its player's slot, with the camera's players, as a camera that picks its players records them, and RVM's masks as
the screens had them, one tile a camera, with each player's box
([RECORDING.md](../../modules/recording/RECORDING.md#the-tracks)). `-sim` plays a recording on the PC
(`camera.replay` on): the PC's perception finds the players in its video again, and with `perception.replay_masks` on
the recorded masks take RVM's place, which is then not made, so the screens show the masks of the recording. A
recording without masks, any before them, plays with `replay_masks` off, RVM making its masks again; with it on, its
frames wait for masks that never come, then show none **(deduction)**. The replay hands the frames on as stored.

The old research recordings are converted to today's layout and played in HD player by the tools in `research/`
([RESEARCH.md](research/RESEARCH.md)).

## The sequencer

The sequencer is a `Playlist` ([SEQUENCER.md](../../modules/sequencer/SEQUENCER.md)) of the states of `HdTrioState`, each
for its duration (`hd_trio_sequencer.py`); a state's value is its audio cue, sent on `/global/state`, so the Max patch
plays `state<value>.wav`. OUTRO is the sequencer's last cue: it ends on the playlist's last entry, at the end of its
time or on stop, so OUTRO stays last. Its start, end and the panel's skip are requests the playlist carries out at the
render's next tick, so the sequencer changes on the render's thread only. It has its tab after the viewports and before
the render it steers (`sequencer`: the states card, `states`, the intro figure's, `intro`, and the session's,
`session`).

The session (`Session`, `session.py`) is one run of the sequencer, recorded or not. Its start, on its card or by OSC's
`/start/recording`, starts the sequencer and, with `record` on, the video recording, in a folder named after its `name`
(OSC's `/group/id`); its stop, `/stop/recording` or the sequencer's end (its `add_end_callback`) ends both. Its
card in the sequencer's tab holds the video and the pose recorders' cards, whose own start and stop record by hand;
the card's `recording` is the video recorder's own lamp. `/global/progress`, the sequencer's progress through the
playlist, is hd_trio's own message (`sound_extras.py`).

Each state composes the layers and hands the render the cross-camera response: none while the player learns the movement, rising in
ENJOY, full in PLAY (`render_states.py`). The render weights each fluid's injections by it, the own camera's by the
player's motion, and gives it to the silhouette. Each screen's density fades faster the more its own player moves,
from `fade_time_still` at rest to `fade_time_moving` at full motion, along the motion squared, on the fluid card
(`MotionFadeFluid2DLayerSettings`), which shows each screen's fade now in `fade_time_used`; the card's
`density.fade_time` is hidden. The fluid is hd_trio's `MotionFadeFluid2D`, which fades its density by the time its
layer (`MotionFadeFluid2DLayer`) works out from the motion it is handed each tick, so the modules' fluid stays as it is.

## The intro figure

A white example figure plays over WHITE_POSE to ENJOY_IN (`INTRO_STATES` in `intro.py`): one camera's player in a
session recording, the same figure on every screen. `Intro` holds a `Player` of its own, the intro card's (its folder
in `data/intro`, its in and out markers kept in the folder), and a `TrackReplay` of `cam_id`'s poses track. The
sequencer's state drives it: entering the intro states plays the recording from the in marker, leaving them stops it,
and the player's return to the in marker at the out marker stops it too, so the figure plays once. The poses run
through a second instance of the app's pose stages, built on the same stage settings: `CameraPoseProducer` on the
replay is its source, its similarity hold is fed by nothing, and its LERP is ticked by the render. Its frames go only
to the intro's own holder (`IntroFrames`), never to the board or the recorders. The render works out the figure's
window once a tick, from its LERP pose, on its camera's image, and draws its lines on every screen in the card's `color`. A new intro is a
session recording: its folder is copied into `data/intro` and picked on the card.
