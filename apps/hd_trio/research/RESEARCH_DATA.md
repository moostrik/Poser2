# hd_trio research recordings

How to read the converted hd_trio recordings in `C:\Developer\DATA\work\matthias\Movement\<version>\<recording>`, in
HD player or in your own tools (Python, R, Excel). The recordings show people: they never leave HDgamma. How each
version computed the movement similarity is in `C:\Developer\DATA\work\matthias\docs\MOVEMENT_SIMILARITY.md`.

## Watching a recording

Start `C:\Developer\DATA\work\matthias\hd_player\hd_player.exe`: it starts with the last recording it opened; the first
time, press `open` and choose a recording's folder. The three cameras play side by side, each with its player's pose
(yellow) and mask (green). Its log is `%LOCALAPPDATA%\HD player\hd_player.log`.

The top row holds the `open` button (another recording; it starts in the last recording's folder), the `?` button
(the help) and a checkbox per track the recording holds, numbered: unchecking one hides it. The bottom row holds the
play/pause button, the timeline (click or drag it to go to a moment) and the previous and next frame buttons. The in
and out markers show on the timeline as brackets: drag one to move it, the picture following; drag it to the start or
end to undo it. Playback loops between the markers, or over the whole recording without them; they are not kept
when HD player closes. Close the window to quit.

| Key                 | Does                                      |
|---------------------|-------------------------------------------|
| space               | play, pause                               |
| left, right arrow   | one frame back, forward                   |
| down, up arrow      | one second back, forward                  |
| `i`                 | in marker at the frame shown              |
| `o`                 | out marker after the frame shown          |
| Shift+`I`, Shift+`O`| go to the in marker, the out marker       |
| `1` to `9`          | show or hide the track of that number     |
| `?`                 | show or hide the help                     |

The top line shows the frame of camera 0, its time in seconds from the start and "(estimated)" for a converted
recording; each camera shows its frame captured nearest to it.

## What a recording holds

One set of files per camera (`<cam>` is 0, 1 or 2), each a whole recording:

| File                                | Holds                                                                     |
|-------------------------------------|---------------------------------------------------------------------------|
| `<cam>_color_000.mp4`               | the camera's video, 23 fps, the original pictures copied, not re-encoded  |
| `<cam>_captures_000.csv`            | a row per video frame: its number and capture time                       |
| `<cam>_headers_000.json`            | the recording's facts: its start, how its times were made, frame counts   |
| `<cam>_tracklets_000.csv`           | every person the detector tracked, a row per person per frame             |
| `<cam>_players_000.csv`             | the player the camera follows, a row per frame it is held                 |
| `<cam>_poses_000.csv`               | the player's pose: 17 body points per frame                               |
| `<cam>_segmentation_masks_000.mp4`  | the player's mask, gray, one picture per video frame                      |
| `<cam>_segmentation_boxes_000.csv`  | where each mask lies in the video picture                                 |

Frame `n` of every `.mp4` is the capture with `frame` `n`, and every `.csv` row names its `frame` and its `timestamp`:
match the files by `frame`. A frame where nobody was found has no row in the people's files.

## The columns

Every `.csv` starts with `frame` (the video frame, from 0) and `timestamp` (s from the recording's start). An empty
cell is a value not there.

| File                 | Columns                                                                                     |
|----------------------|---------------------------------------------------------------------------------------------|
| `captures`           | per file, whether it has the frame (`1`, `0`), and its latency, empty in these recordings   |
| `imu`, `sensor`      | `tilt`, `roll` and `exposure`, `iso`: empty in these recordings, the old ones hold none       |
| `tracklets`          | `id` (the detector's track), `status`, `box_x`, `box_y`, `box_width`, `box_height`, `age` (frames), `track_id` (the player's slot, empty when not the player) |
| `players`            | `slot`, `track_id`, `status`, `box_x`, `box_y`, `box_width`, `box_height`, `player_timestamp`, `created_at`, `last_active` (s), `device_id`, `device_age` |
| `poses`              | `track_id`, `box_x`, `box_y`, `box_width`, `box_height`, then per point `<point>_x`, `<point>_y`, `<point>_score` |
| `segmentation_boxes` | `tile`, `track_id`, `box_x_px`, `box_y_px`, `box_width_px`, `box_height_px`                 |

- A box (`box_*`) is in fractions of the picture, 0 to 1, from its top left; `*_px` is in pixels.
- A pose's points are in its box: a point's place in the picture is `box_x + <point>_x × box_width`, and likewise for y.
- `<point>_score` is the model's confidence, 0 to 1; below about 0.3 a point is a guess **(deduction)**.
- The points, in COCO order: `nose`, `left_eye`, `right_eye`, `left_ear`, `right_ear`, `left_shoulder`,
  `right_shoulder`, `left_elbow`, `right_elbow`, `left_wrist`, `right_wrist`, `left_hip`, `right_hip`, `left_knee`,
  `right_knee`, `left_ankle`, `right_ankle`. The model names left and right as in an unmirrored picture, so on these
  mirrored pictures its left may be the person's right **(deduction)**.
- `status` is `NEW`, `TRACKED`, `LOST` or `REMOVED`: a player is `LOST` while the detector misses them and `REMOVED`
  once given up.
- The pictures are mirrored as the installation showed them.
- A mask picture holds each player's mask at the crop size, 255 the player and 0 the rest; it lies over the video in
  the box of its `segmentation_boxes` row (`tile` 0 is the picture's left part).

The headers' `tracks` say which model and which version of our code made the poses and masks (`info.models`,
`info.commit`).

## Time

The old recorder kept no capture times, so the times are estimated, and `info.timing` in the headers says how:

- The recorder cut each camera's video every 10 s on one timer. A clip's frames are spread evenly over its 10 s, so
  a frame's time is off by up to about 0.2 s, most in the first and last 10 s **(deduction)**.
- The last clip's length is unknown: its frames are at the mean rate of the full clips (`last_chunk_fps`).
- Each camera keeps all its frames; the cameras differ by 0 to 4 frames per clip, and `info.cameras` lists each clip's
  frame count per camera.
- `info.start_unix` is the recording's start on the Unix clock (s since 1970, UTC): from the old pose file to the
  millisecond (`start_from` `POSE_H5`), else from the folder name to the second, read in the converting computer's
  time zone, Amsterdam on HDgamma (`FOLDER_NAME`) **(deduction)**.
  A frame's Unix time is `start_unix + timestamp`, which is how EEG and audio are lined up.
- v2's files were tagged 30 fps; their true rate is about 23 (`source_fps_tag`, `measured_fps`).
- The poses and masks were made afterwards from the video, one per frame, so they carry the video's times exactly.
- Read a video from its start, or match its frames by the captures CSV's `timestamp`: a jump to a frame number can
  land a frame early in some readers, ours included.

## Reading with pandas

```python
import json
import pandas as pd

folder = r'C:\Developer\DATA\work\matthias\Movement\v4\<recording>'
poses = pd.read_csv(fr'{folder}\0_poses_000.csv')               # empty cells as NaN
info = json.load(open(fr'{folder}\0_headers_000.json'))['info']
poses['unix_time'] = info['start_unix'] + poses['timestamp']
poses['nose_x_picture'] = poses['box_x'] + poses['nose_x'] * poses['box_width']
```

A mask picture reads with OpenCV (`cv2.VideoCapture`), its first channel the mask.
