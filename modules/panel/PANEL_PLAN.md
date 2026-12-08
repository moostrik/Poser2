# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. A real list of layers

A viewport owns the layers placed in it, and each layer owns its settings. Today each app has a fixed pool of monitor slots instead: a `Monitor` enum member per slot (`FLUID_0`, `FLUID_1`) and a settings group per slot in `MonitorsSettings`. The store saves every slot whether it is placed or not, a layer can sit in only one viewport unless it has no settings (`LayerLists.everywhere`), and a kind runs out when its two slots are used. The textbook layer list (OBS scene items, Photoshop layers) has none of this: a layer is made when it is placed, with its own settings, and is gone when it is removed. Only placed layers are saved, inside the viewports file. Each step leaves the repo working.

A1. Settings core and the link: a group list. The settings tree is fixed when it is built: `BaseSettings.__init__` makes one child per `Group` (base_settings.py), and a list `Field` holds only plain or enum values (field.py), so the tree cannot hold a layer's settings per placement. The panel's side is fixed too: its mirror is built once from `describe()` (server.py), `ValueDiff` lists every field once (mirror.py), `AppLink.watch` binds every field once (process.py), and the link carries only a field's new value (`set`), so a layer added at runtime would never reach the other process. The tree has leaves (`Field`, a value) and nodes (`Group`, one child); the textbook tree (JSON Schema's array of objects, Qt's property tree) adds a node that is an ordered collection of children, each of a kind.
- A new node type beside `Group`, `GroupList`: an ordered list of children, each of a kind. It shares the noun with `Group` because it is many of what a `Group` is one of. Each child is an instance of its kind's settings class, from a registry the app gives (kind → (class, defaults)); a new child takes its kind's defaults.
- Each child has a stable id, unique in the tree and made by a counter when it is added, so a child moved into another list keeps it; a child loaded without one (a hand-written or older file) gets one. Its path, its marks, its fold and highlight state and its overlay use the id (`viewport_1.layers.<id>`), and the order is kept apart, so a remove or a move does not shift another child.
- It is serialized as an ordered list of `{id, kind, ...settings}` (`to_dict`); a load replaces the children (`update_from_dict`). The id is saved, so the panel's state finds a child again after a restart.
- Adding, removing or moving a child fires the list's `Broadcast`; a child's own fields bind and fire as any group's. A component that binds a child unbinds it when the child goes.
- A reader on another thread (the render's tick) reads the order as a copy, so it never sees a half-changed list.
- Sharing inside a child's settings class stays (the pose monitor's `stage` into its `data`). Sharing across a child's edge is refused.
- The mirror describes each kind's class once, in a `kinds` table of `describe()` beside `enums`, which `build_mirror` turns into classes before the tree, and builds a child from its kind (mirror.py `describe`, `_make_class`). `walk`, `find`, `mirror.reset`, `ValueDiff` and the panel's `Marks` take paths with a child's id.
- The link carries a tree patch, as JSON Patch does. Panel → app, which sends each write at once (`AppLink._written`): `add` (a kind, an id and its values at an index), `remove` and `move` at a list's path, in the same pipe as `set`, so they keep their order. App → panel, which sends polled value diffs (server.py `_link`, `ValueDiff.changes`): the app's tree changes a list's shape only on a load, so `ValueDiff` reports a changed list as one `replace` of its children (ids, kinds and values) and rebuilds its entries. The receiving side changes only that list, and `ValueDiff` and `AppLink` bind or unbind only its children's fields.
- What `initialize`, `update_from_dict` and `to_dict` do for every other field and group stays as it is.
- Tests: settings and mirror tests in modules/settings/tests (a child with `options`, `texture` → `names`, rebuilt on the mirror side included), and link tests in modules/panel/tests. There is no user yet. Checks: those tests, pyright.

A2. Panel on the group list. `LayerLists` builds kinds and slots from the enum's `kind`. `free`, `free_kinds`, `everywhere` and the dim chips exist only because slots run out, and `LayerList._rebuild` finds a row's settings by the slot's name (controls.py).
- `LayerList` shows a `GroupList`, one row per child: a chip drop is an `add`, a drag a `move`, the remove icon a `remove`.
- A chip drop or an add-menu pick always adds a new child of the kind. The add menu lists every kind, and no chip dims.
- Moving a row, within its list or into another, moves the child with its settings and its id.
- The tune overlay builds on the child's own settings.
- Two children of one kind may sit in one list. They are two layers, each updated every frame.
- The slot-based list stays until A4, for the apps that have not moved.
- Checks: panel tests on a test tree (test_controls, test_page, widget_page), pyright.

A3. Render and deep_flow on the group list. `_make_monitors` builds one layer object per slot and per camera in the render's `__init__`, and `allocate()` reserves GPU memory for every slot, placed or not (deep_flow_render.py).
- deep_flow's `Monitor` becomes its kinds, with one member per kind and no slot numbers. A kind → layer factory makes one layer per camera, or hands out a chain layer the render owns (Final, `self.L[ChainLayers.fluid]`).
- A layer is made and allocated on the render tick when its child appears, on the main thread where the GL is. When the child goes, only what its factory made is deallocated.
- `Viewports` keeps each viewport's stack of children, by id. `stacks`, `shown`, `_monitor_layers` and `_wire_pose_monitors` work on them.
- deep_flow's `layers` fields become `GroupList`s, and its viewports file holds only placed layers.
- A placed layer starts from its kind's defaults, so each flow kind defaults to its own stage's output. Today every flow monitor's `texture` is "output.velocity" (monitor_2d_layer.py `Monitor2DLayerSettings`) whatever its stage; where a stage has no such port, `_pick` falls back to its first output, so the picture is right and the panel names a texture the stage lacks. Each kind's default is its stage's main output, named from the stage's ports as they are when this is built (his files use `depth.filled` for view, `output.density` for bridge and fluid). The registry maps a kind to its class and its defaults (kind → (class, defaults)), as `Group(defaults=)` does for one child; a test per kind checks that its default names a port of its stage. Motion's view stays COLORMAP.
- Checks: render viewport tests, deep_flow settings-file tests, panel tests, pyright. He checks deep_flow's panel in the app.

A4. low_flow and hd_trio on the group list, then the slot code goes. The two apps keep slot enums and `MonitorsSettings` until they move.
- Both apps move to kinds and the layer factory. hd_trio's camera readings, view pose and silhouette are chain layers the render owns, like Final.
- Their flow kinds take the same per-stage `texture` defaults as deep_flow's (A3), the fluid in 2D.
- Their viewports files (low_flow settings and wave_test; hd_trio studio and umu) and their tests follow. hd_trio's run in `.venv-oakd`.
- Removed: the enums' `kind` property, `MonitorKind`, the `MonitorsSettings` slot groups, the `Group(layers=True)` hint (its line in SETTINGS.md, the mirror's `_GROUP_HINTS`, `test_the_group_hints`), and A2's slot-based list.
- Checks: the two apps' settings-file tests, panel and render tests, the guard tests, pyright.

A5. The 3D monitor's zoom 1 frames the box. Built after A4, when the fluid's zoom sits in one place. He zooms to about 0.6 on every 3D monitor, so zoom 1 does not frame the box as its description says. `Orbit.eye` (modules/flow/visualization/orbit.py) puts the camera at `zoom × radius / sin(fov / 2)`, with `radius` the half diagonal of the box: the distance at which the box's bounding sphere fits the narrower field of view. That fits from every angle, so seen from any one angle the box fills much less of the view than it could; from the front a flat volume (depth well under its width) fills about half the height **(deduction)**. And `zoom` multiplies the distance, so a smaller zoom is closer: 0.6 is a zoom in, the reverse of the word.
- Zoom 1 is the nearest distance at which the box's eight corners, projected from a fixed diagonal view for the viewport's aspect, all fall inside the view, as a "frame all" does. The diagonal view looks along the direction where the box's projection is largest: for a box w × h × d it is the direction (h·d, w·d, w·h), whose projected area w·h·|vz| + w·d·|vy| + h·d·|vx| is largest there; for a cube that is 45° yaw and 35.3° pitch, through a corner, and for a flat volume it leans toward the front. The distance is kept while he orbits, so the box keeps its size as it turns and seldom crops (the textbook orbit camera).
- `zoom` is a magnification: the distance divided by it, so above 1 comes closer. `dolly` and the field's range (`ZOOM_LIMITS`, (0.4, 4.0) today) follow, and the saved zooms in the deep_flow viewports file are converted to the new meaning.
- Checks: modules/flow/tests/test_orbit.py, for the eight corners at zoom 1 inside the view from the diagonal view and one on its edge, for several box shapes and aspects, and the distance the same at other yaws and pitches; test_monitor_mouse; pyright. He checks it by eye.

Documents: modules/settings/SETTINGS.md (the group list, the tree patch), PANEL.md (the layer lists, the link), modules/render/RENDER.md#viewports, modules/flow/MONITOR.md (the defaults, the orbit's zoom).

## The rules it touches

- Prefer not to change what `initialize()`, `update_from_dict()` and `to_dict()` do: A1 adds a node type beside `Group`, and their meaning for every other field and group stays
- Remove obsolete pathways instead of leaving parallel legacy ones: A4 (the slot code goes once no app uses it)
- Keep settings files in sync with code changes: A3, A4, A5 (the saved zooms)
- Components that `bind()` must `unbind()` the same callbacks on teardown: A1, A2 (a child's controls and layer when it goes)
- Create textures, FBOs and shaders at setup or on a resize, not per frame (gl.md): A3 makes a layer's resources when the user places it, once, not per frame
- Pair every creation with its destruction (gl.md): A3
- Settings connect the user and a component, not two components: A1
- Similar things share the noun and differ by a qualifier: `Group`, `GroupList` (A1)
- A setting's default is the textbook value (flow.md): A3 (each stage's output), A5 (zoom 1 frames the box)
- A document describes what is built: A1–A5
