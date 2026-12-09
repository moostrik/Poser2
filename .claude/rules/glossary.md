---
description: The one name for each thing that more than one package uses, and the names it had before
---
# Glossary

Names for things that more than one package uses. Each bullet gives the name and, after "not", the names that thing had before. A word after "not" is free for anything else.

## Modules and apps

- A component's settings object: `settings` / `self.settings`; not `config`, `_config`
- A settings class: `<ClassName>Settings`, after the class it configures
- The app's named file of the whole tree: "settings file"
- A group's named values, loaded into any group of its class: "preset"
- The id of a tracked person: `track_id`; not `tracklet_id`, `pose_id`
- A time stamp: `timestamp`; not `time`, `time_stamp`
- Camera identifiers: `cam_id`, `num_cams`, `cam_tracklets`; not `camera_id`, `num_cameras`. Class names keep `Camera` (`CameraFrame`, `CameraTracklet`)
- The number of tracked people: `max_players`; not `num_players`, `max_poses`, `num_tracks`, "id slots"
- A person in panel text and docs: "player"; not "person", "participant"
- The pose frame: `Frame` / `FrameCallback`; every other frame type is qualified: `CameraFrame`, `CameraFrameCallback`, `FaceFrameCallback`, `LightFrame`, `LightFrameCallback`
- The sequencer's state on the board: `HasSequencerState`, `set_sequencer_state`, `get_sequencer_state`; not `HasSequence`, `set_sequence`
- A sequencer's state and its progress: `state`, `state_progress`; not `stage`, `stage_progress`
- Feature words in full: `Velocity`, `Symmetry`, `Confidence`, `Foreground`, `DenseFlow`, `MotionTime`, `Temperature`, `Compositor`, `Geometry`; not `Vel`, `Sym`, `Conf`, `Frg`, `DFlow`, `MTime`, `TEMP`, `Comp`, `Geom`
- Exponential moving average: `Ema`; not `EMA`
- An on/off switch: `enabled`; not `active`
- A timed sequence of one kind of data in a recording: a "track"; not `stream`, `frame type`
- A frame's IMU tilt and roll and its sensor's exposure and ISO: `imu` (`ImuReading`) and `sensor` (`SensorReading`), recorded together as the `camera` track; not `readings`, `FrameReadings`
- A box's columns in a recording: `box_x`, `box_y`, `box_width`, `box_height`, ending in `_px` for pixels; not `x`, `y`, `width`, `height`
- A layer that draws into a target it is given and owns none: `Draw`; not `Renderer`
- The fields of a settings class that belong together, from one `block` hint to the next: a "block"; not `newline`, `row_label`
- A screen region of the render window holding a list of layers: "viewport" (`Viewports`, `viewport_0`); not "viewer"
- The stage from camera images to what is in them (upload, crop, detection, pose, segmentation, the frame join): perception (`modules/perception`, `Perception`, `PerceptionFrame`, `setup.perception`, the perception monitor); not `inference`, `input`. `inference` names only a model's run
- The stage that chooses the players from a camera's tracklets: the "player selector" (`PlayerSelector`, `player_selection.py`, `select_players`); not `PerCamTracker`, "picker"
- American spelling: `center`, `visualization`, `color`; not `centre`, `visualisation`, `colour`

## Apps

- Settings groups shared by the apps: `setup`, `session` / `control`, `tracker` (white_space), `player_selector` (hd_trio, low_flow), `input_fps`; not `record` / `core`, `track`, `fps`
- An app's renderer: `<App>Render`
- The camera count at an app's root: `num_cams`, separate from `max_players`
- The gate on the group's similarity: "group sync" (`group_sync`, `GroupSync`, `GroupSyncGate`); not "full sync". The OSC address stays `/global/sync`

## Pipelines

- A chain of stages that hand items on, from a source to a sink: a "pipeline"
- A unit of a pipeline that takes items and hands on its results: a "stage"
- A stage that makes items and takes none: a "source"
- A stage that takes items and hands none on: a "sink"
- The pipeline from the cameras to its sinks: the "data pipeline"
- The pipeline inside the render, from the board to the screen: the "render pipeline"
- A stage that puts together items with the same capture time: a "join"
