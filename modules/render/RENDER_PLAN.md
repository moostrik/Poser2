# Render plan

What is left to do in `modules/render`.

These stay as they are, on the user's word:

- The similarity silhouette's thresholds stay in `SimilaritySilhouetteLayer`.
- The 2D and 3D flow layers stay separate until the flow is finished: their code is not shared and their files are not regrouped.
- `CropLayer` stays in `modules/render/modules/perception`, because it cuts the image to the pose model's crop.

The pixel buffer and fence code of `general/screen_recording` is not in this plan: `gl.PixelBufferPool` holds it, and `ScreenCapture` and `ScreenPreview` use it (GL plan D1, built in d1be9840). The pack and unpack alignment constants and their set-back in those two files go in GL's alignment item, where every transfer sets its own alignment.

## A. Monitoring: viewers, and each stage's monitors

The viewers and each stage's two monitors are built in deep_flow and low_flow ([RENDER.md](RENDER.md#viewers)); the check is left. What a stage computes stays in its settings; how a monitor draws is the monitor's.

1. **A10 The Render tab as the viewers' layer lists.** Today (A9) a monitor holds `enabled`, `viewer` and a typed `z`: two monitors can share a z, the viewer panel (`ViewerStacks`) lists every monitor of viewer 0 and cannot move one, and the monitors are spread over the tabs: the stages' in the flow tab, so a flow file changes them, the perception's, the pose's and the time series in the render tab. Switching a monitor on means scrolling or switching tabs to a list far from it. Fix, the textbook layer list per output (OBS's sources, After Effects' layers), where each layer opens to its own settings:
   - The Render tab holds `freeze_frame`, the viewers and the colors, nothing else. Every monitor's settings move under the render (`setup.render.monitors.<name>`, e.g. `motion_1`), so they save with the setup and no flow, perception or pose file touches a screen. The stages, the perception and the pose keep only what they compute.
   - Each app has an `IntEnum` of its monitors, the show (the fluid's picture) among them, mapped to their settings in the app, and its own `ViewersSettings` subclass with four lists typed on it (`modules/render` cannot know an app's enum): `viewer_0` (the output) to `viewer_3`. Being in a list is being drawn; the order is the stack. A monitor is in one list at most; where a loaded file has it in both, `Viewers` keeps its first place.
   - A viewer is used when its list holds a monitor; the window is divided among the used viewers, so an empty one costs no screen. Viewer 0 is always used. In the Render tab the four lists sit two by two; an empty list is one line, its add dropdown. `num_viewers`, `ViewerCount`, the viewers' switches and the hidden `monitors` paths field go.
   - Each list shows its monitors top layer first, one row each: name, up/down arrows, remove. A row unfolds into that monitor's card as it is today (texture, view, Advanced; or the perception's, the pose's, the time series' fields). Under the list an add dropdown offers the monitors in no list; an added monitor goes on top. A removed monitor keeps its settings. One panel control for the list, built on `SortableList`'s order logic, that builds each row's card with the page's card builder in list order.
   - The show is a layer like the monitors: `setup.flow.fluid.show`, `ShowMonitor` and `SHOW_Z` go.
   - `MonitorSettings` (`enabled`, `viewer`, `z`) goes, and so do `PlacedMonitor`'s z logic, `fit_switches`, the `ViewerStacks` control, `Widget.viewer_stacks` and `Field.count`.
   Moves with it: both apps' settings and renders; the monitor layers on `MonitorSettings` (`monitor_2d_layer`, `perception_monitor_layer`, `pose_monitor_compositor`, `time_series_layer`); the stage layers that fill a monitor's texture names, at its new place; the setup files get the monitors' settings and the lists (each enabled monitor in its viewer, by z, then declaration; the show at the bottom of viewer 0 where it was on; the stage monitors' settings from each app's flow `settings.json`), and every flow file loses its monitors and `show`; the tests of the panel, settings (`test_widget`), render (`test_viewers`) and both apps' `test_settings_files`; RENDER.md, PANEL.md, SETTINGS.md; `.claude/rules/panels.md` "A component's monitors come last in its settings" is changed to say a flow app's monitors sit in its render.

2. **A5 Check.** In both apps, by his eye: up to four viewers, the empty ones taking no screen, two textures of one stage over each other, the order set in the lists, viewer 0 alone as the output; the render's GPU time with monitors off the same as before.

A viewer in a window of its own (after the GL window probe of what an extra window costs) comes after A, on the same `viewers`. 

Rules it touches:

- Prefer `IntEnum` over string keys: the monitors.
- Keep presets and settings schemas in sync: the setup and flow files.
- Remove obsolete pathways: `MonitorSettings`, `num_viewers`, the viewers' switches, `ViewerStacks`, the show's switch, the monitors in the flow, perception and pose groups.
- `modules/` must never import app code: each app types its lists on its own enum.
- Settings connect the user and a component: the lists are the user's, the render reads them.
- panels.md, a component's monitors come last in its settings: changed, the monitors sit in the render.
- Name a concept after what it is in the domain: viewer, monitor.
