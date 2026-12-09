# Render

`modules/render` holds the layers that draw to the screen. An app builds its picture from them.

## What it holds

Three categories, each a folder. A layer is found by what it draws, not by its technical kind.

| Category   | Holds                                                               | Contents                                                               |
|------------|---------------------------------------------------------------------|------------------------------------------------------------------------|
| `modules/` | the layers that draw a module's data                                | `pose/`, `camera/`, `tracker/`, `perception/`, `flow/`, `board/`       |
| `general/` | the layers that draw no module's data and are useful to any app     | `layer_compositor.py`, `lut_grade.py`, `screen_recording/`             |
| `shared/`  | the layers that are not general and that more than one app uses     | `perception_monitor_layer.py`, `pose_monitor_compositor.py`, `viewports_draw.py` |

`general/screen_recording/` is described in [SCREEN_RECORDING.md](general/screen_recording/SCREEN_RECORDING.md).

A layer that is not general and that one app uses sits in that app, in `apps/<app>/render/layers/`. It moves to
`shared/` when a second app takes it.

Beside the categories, the package's root holds what every layer uses: `LayerBase` and `HasCaptureTime`
(`layer_base.py`), `DataCache`, the render's reader of the board (`frozen_board.py`), the window's
layout (`subdivision.py`), and the viewports (`viewports.py`).

## Packages

A category holds packages, and a general layer that is one file sits in `general/` itself. A package is named after
its subject: a module, a kind of work, a shared thing. It holds its layers and, in `shaders/`, the shaders of those
layers, so a shader sits with the layer that uses it.

```
modules/render/
  modules/   pose/  camera/  tracker/ (with panoramic/)  perception/  flow/  board/
  general/   layer_compositor.py  lut_grade.py  screen_recording/
  shared/    perception_monitor_layer.py  pose_monitor_compositor.py  viewports_draw.py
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

## Viewports

A viewport is where you look; a monitor is a layer that a viewport shows. deep_flow, low_flow and hd_trio have four
viewports, side by side in the main window, each a group in the render tab's viewports: `render.viewports.viewport_0`, the
output, to `viewport_3`. A viewport's group (`ViewportSettings`) holds `enabled`, whether it is on in the main window, and
`layers`, its monitors. An app declares `layers` in its own `ViewportSettings`, since `modules/render` cannot know an
app's monitors. That class is the render's `viewports` group, after the render's own fields and groups, with presets of its own
(`data/presets/ViewportsSettings/<name>.json`) and no files of its own: the settings file holds it with the rest of the
tree. The render reads it from its own settings group.

`layers` is a group list ([SETTINGS.md](../settings/SETTINGS.md#group-lists)) of the app's kinds of monitor,
`Monitor`, each with its settings class and its starting values (`MONITORS`):

- Placing a monitor makes it, with its own settings, and removing it removes them, so a viewports preset holds only the
  placed monitors, each beside its id, kind and whether it is on. One kind may be placed in several viewports, or twice in one, each a
  monitor of its own; a flow kind starts on its stage's main output ([MONITOR.md](../flow/MONITOR.md)).
- `Viewports` keeps each viewport's stack, its list's first at the bottom, and a monitor for each child, by its id;
  at each update it makes the monitor of a child that is new, turned on, or that a load made again, by the app's
  `make`, and hands back what it made and what went (`ViewportChanges`). A child turned off (the panel's eye) loses
  its monitor and keeps its settings. A new monitor's layers are allocated on that tick, on the main thread, and a
  gone one's deallocated. A child moved into another viewport keeps its monitor.
- The final picture, the fluid's picture through the flow tab's LUT (`flow.lut`), is a kind whose monitor hands out
  a layer of the chain (`Monitor.owned` false) and has no settings (`EmptyLayerSettings`); the render keeps that
  layer when the monitor goes. In hd_trio the cameras' readings are such a kind
  too.

- Being in a list and on is being drawn; the list's order is the draw order, its first at the bottom.
- The main window is divided among the viewports that are on and hold a child (`Viewports.panels`), so an empty
  one or one that is off costs no screen, and turning a layer off does not move the others; with none, the main window shows only its background. A viewport switched
  off keeps its layers.
- `enabled` decides only the main window: viewport 0's stack goes to the output's window and the screen recording
  whether it is on or not. Viewport 0 may be empty: its stack then holds no monitor. Its monitors are updated always; a monitor only in viewports that are off is not
  (`Viewports.shown`, in the chain's order).
- The monitors' settings save with the viewports, in the settings file and in a viewports preset, and no flow preset
  touches a screen. The stages, the perception and the pose hold only what they compute. Viewport 0 is the output, so
  the viewports decide what the audience and the screen recording see.
- The render tab shows each viewport as its list, with its `enabled` switch at the right of the list's title, and
  the list's monitors as rows, the bottom first, each with its monitor's settings behind its
  `tune` icon ([PANEL.md](../panel/PANEL.md#the-layer-lists)).
- A viewport takes the shape of the lowest monitor in its stack.
- The main window is cleared to `render.window.operator_background`, the operator window's look in each flow app's
  window manager settings, before the viewports are drawn, so what is transparent in a monitor shows that color; the
  output's own window and the other windows stay black.
- Viewport 0 is the output: the output's window and the screen recording take it. Used alone, it fills the window as it
  fills the output's, without borders and at its blend.
- A monitor in no list is neither updated nor drawn, so the names of its textures are not filled in before it is shown.

In deep_flow and low_flow, `ViewportsDraw` (`shared/viewports_draw.py`) does the viewports' part of the render: it
allocates and frees the monitors' layers as the stacks change, lays the panels out for window 0's size, and draws the
panels or the output alone, and hands the screen recording the output's monitors. The app's chain gives it two things:
a monitor's shape and a chain place's allocation, `None` for a panel-sized place. Each render keeps its chain, its
monitors (`_make_monitor`) and how a frame runs through its stages. hd_trio draws its own: a row per viewport, each
camera in it, without a screen recording.

## The pose monitor

`PoseMonitorCompositor` is given a window (`set_window`), an upright rect on the camera image or a `PointPlacement`, a
window that places the points itself and may turn, and draws in it the pose of its stage: one player, the lowest track
id, in the lines' own color, so two monitors on two stages differ, or in the color an app hands in (`line_color`). The
pose's features go over it, in the plot's own colors; a feature drawn per track takes the players' colors an app hands
in (`track_colors`). It knows nothing of what the window comes from, a crop, the
input or a view, so it lies over any layer that shows the same window. The flow apps give it their view's: deep_flow
and low_flow a rect, hd_trio its `ViewWindow`, which turns with the player. The lines are drawn again only when the
pose, the window or their look changes.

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
