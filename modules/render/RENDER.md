# Render

`modules/render` holds the layers that draw to the screen. An app builds its picture from them.

## What it holds

Three categories, each a folder. A layer is found by what it draws, not by its technical kind.

| Category   | Holds                                                               | Contents                                                               |
|------------|---------------------------------------------------------------------|------------------------------------------------------------------------|
| `modules/` | the layers that draw a module's data                                | `pose/`, `camera/`, `tracker/`, `perception/`, `flow/`, `board/`       |
| `general/` | the layers that draw no module's data and are useful to any app     | `layer_compositor.py`, `lut_grade.py`, `screen_recording/`             |
| `shared/`  | the layers that are not general and that more than one app uses     | `perception_monitor_layer.py`, `pose_monitor_compositor.py`            |

`general/screen_recording/` is described in [SCREEN_RECORDING.md](general/screen_recording/SCREEN_RECORDING.md).

A layer that is not general and that one app uses sits in that app, in `apps/<app>/render/layers/`. It moves to
`shared/` when a second app takes it.

Beside the categories, the package's root holds what every layer uses: `LayerBase` and `HasCaptureTime`
(`layer_base.py`), `DataCache`, `ColorSettings`, the render's reader of the board (`frozen_board.py`), the window's
layout (`subdivision.py`), and the viewers and what a monitor's settings hold first (`viewers.py`,
`monitor_settings.py`).

## Packages

A category holds packages, and a general layer that is one file sits in `general/` itself. A package is named after
its subject: a module, a kind of work, a shared thing. It holds its layers and, in `shaders/`, the shaders of those
layers, so a shader sits with the layer that uses it.

```
modules/render/
  modules/   pose/  camera/  tracker/ (with panoramic/)  perception/  flow/  board/
  general/   layer_compositor.py  lut_grade.py  screen_recording/
  shared/    perception_monitor_layer.py  pose_monitor_compositor.py
```

A shader useful to any app (a mask operation, a blend, a tint) sits in `modules/gl/shaders/` ([GL.md](../gl/GL.md));
an app's own shader sits in that app.

`modules/render` is the package: apps import it (`from modules import render`) and use its `__init__.py`'s names
(`render.PoseCompositor`); the categories order it inside. No other module imports it (`tests/test_layering.py`).

## The camera's readings

`CameraReadingsDraw` draws each camera's frame rate, tilt and roll over that camera's own view. The pinned camera
badge says only its color and the slowest rate; the readings say which camera and which value, where the operator is already looking.

## The panorama

`modules/tracker/panoramic` draws white_space's calibration strip: `PanoramaCompositor` and its five Draw classes. How
to read it, and why each line sits at its depth, is in white_space's
[CALIBRATION.md](../../apps/white_space/docs/CALIBRATION.md) (*Reading the panorama*, *Two axes, and the depth that
varies*). The layout's reasons:

- `marks.py` builds each mark once for both `MarkDraw` and `LabelDraw`, so the two cannot disagree about where a
  person is.
- A label never moves sideways to make room: x carries the bearing, so a shifted label would claim one the person is
  not at. Only its side flips, at the strip's right edge, because `Text.draw_box_text` does not clamp and the Fbo would
  cut the text off.
- The labels are drawn last, so nothing lies over text; the seams are drawn under the grid, so the lattice reads over a
  band.

## Viewers

A viewer is where you look; a monitor is a layer that a viewer shows. deep_flow and low_flow have
`render.viewers.num_viewers` viewers, 1 to 4, changed live, side by side in the main window, each with its switch in
`enabled`. Every monitor's settings start with its place: `enabled`, `viewer` and `z` (`MonitorSettings`).

- A viewer draws its monitors that are on, by `z`, then the chain's order, then the monitor's number, so a former stage
  lies over a latter by its `z` (`Viewers`).
- A monitor switched on, or moved to another viewer, goes on top of that viewer's stack: one above its highest `z`. The
  viewers compare with their last update; where a `z` changed as well, a settings file was loaded and its values stand.
- A viewer above `num_viewers` is not drawn; its monitors keep their settings.
- The panel of `render.viewers` shows each viewer's switch and its monitors from top to bottom, with their own `enabled`
  and `z` ([PANEL.md](../panel/PANEL.md#the-viewers-stacks)); the app's `MONITORS` lists them.
- A viewer takes the shape of the lowest monitor in its stack.
- Viewer 0 is the output: the output's window and the screen recording take it, its panel on or off. The only panel on,
  it fills the window as it fills the output's, without borders and at its blend.
- The show, the fluid's picture, is a monitor with one switch (`fluid.show`): on, it is in viewer 0 at `z` -1, under
  every other monitor, whose `z` is 0 or higher.
- A monitor in no viewer that is on, the output apart, is neither updated nor drawn, so the names of its textures are
  not filled in before it is shown.
- The monitors are the stages' `monitor_0` and `monitor_1`, the perception's, the pose's, the time series and
  the show.

## The pose monitor

`PoseMonitorCompositor` is given a window, a rect on the camera image (`set_window`), and draws in it the pose of its
stage: one player, the lowest track id, in its track color. The pose's features go over it. It knows nothing of what
the window comes from, a crop, the input or a view, so it lies over any layer that shows the same window. The flow apps
give it their view's. The lines are drawn again only when the pose, the window or their look changes.

## Freeze frame

deep_flow and low_flow read the board through a `FrozenBoard`. While `render.freeze_frame` is on, it
gives what the board held when it was switched on: every stage's poses and windows, the tracklets, the players and the
time series, and no new frame. So all the monitors show one moment, and a changed setting, another stage included,
shows on it. The fluid runs on.

## Kinds of layer

| Kind         | Owns               | Draws                     |
|--------------|--------------------|---------------------------|
| `Layer`      | its FBO or texture | into its own              |
| `Draw`       | no target          | into a target it is given |
| `Compositor` | an FBO             | other layers into it      |

A layer hands out its Fbo, SwapFbo or SwapTarget, never one buffer of a pair.

## Names

- A layer's class: what it draws, then its kind (`TrackletDraw`, `PoseCompositor`).
- A shader: the operation it does, without a `Shader` ending; the `shaders` package in front says what it is
  (`shaders.PosePointLines`).
