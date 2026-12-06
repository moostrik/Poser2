# The 2D and 3D flow systems

**Units.** The flow's quantities are in L ([the domain's shorter side](#the-domain-and-l)), L/s, L/s², seconds,
ms, a dye from 0 (clear) to 1 (fully dyed), a warmth from −1 to 1, and a share of the box's depth.

Two app-independent flow systems, each a pipeline of three stages, motion, bridge and fluid: the
2D flow, a velocity on the image plane, and the 3D flow, a velocity with a component toward the
camera. Either system takes either kind of camera. An app picks a system and wires its cameras
to it.

"Code" is what the files show; **(deduction)** marks what is inferred from them. This document
holds what the stages share; each stage's design is its own, named after its package, and what is
next is in the one plan:

| Document                             | Holds                                                                                       |
|--------------------------------------|---------------------------------------------------------------------------------------------|
| [FLOW_PLAN.md](FLOW_PLAN.md)         | what is next: the main lines in order, their items, the details, what is parked             |
| [INPUT_THREADS.md](INPUT_THREADS.md) | the threads a frame passes from the camera to the render, and the cadence                   |
| [VIEW.md](VIEW.md)                   | the view stage: the crop in 3D, the mask, the depth read and filled                         |
| [COLOR.md](COLOR.md)                 | the color stage: the density's color graded, matted and premultiplied from the view         |
| [MOTION.md](MOTION.md)               | the motion: when it measures, the Lucas–Kanade solve and the depth velocity, their settings |
| [BRIDGE_2D.md](BRIDGE_2D.md)         | the 2D bridge: what it does differently from the 3D's                                       |
| [BRIDGE_3D.md](BRIDGE_3D.md)         | the 3D bridge: the filters, the readings, the mix and its outputs' units                    |
| [FLUID_2D.md](FLUID_2D.md)           | the 2D fluid: its settings as the 3D's, what it does differently                            |
| [FLUID_3D.md](FLUID_3D.md)           | the 3D fluid: how it takes the bridge, its fields, density and look                         |
| [RESOLUTION.md](RESOLUTION.md)       | every size the picture and the motion pass through, and why                                 |
| [MONITOR.md](MONITOR.md)             | the monitors' views                                                                         |
| [TIMING.md](TIMING.md)               | every stage's GPU time in deep_flow                                                         |

hd_trio runs its own copy of the 2D system (`apps/hd_trio/flow/`) and of its layers
(`apps/hd_trio/render/layers/flow/`), taken as they were; the 2D in `modules/flow` and `render/modules/flow` is
low_flow's.

## The goals

The flow's goal: the player's motion into the fluid, shown as sharp, translucent patterns at 4K
([FLUID_3D.md](FLUID_3D.md#the-goal)). Each stage's goal, stated in its own document:

| Stage                                 | Goal                                                                                         |
|---------------------------------------|----------------------------------------------------------------------------------------------|
| [the view](VIEW.md#the-goal), one frame  | who, where and how far: the player's image, mask and depth, agreeing pixel for pixel at the motion's size, adding no noise of its own |
| [the color](COLOR.md), one frame      | what the dye looks like: the player's color graded, matted and premultiplied by the mask's feathered copy |
| [the motion](MOTION.md#the-goal), two frames | the player's velocity per pixel, x, y and z in widths/s, with as little noise as possible while it keeps as much of the real motion as possible |
| [the bridge](BRIDGE_3D.md#the-goal)   | the motion translated into what the fluid takes, and held between the camera's frames        |

A stage is judged against its goal on its own output, the stages after it neutral: a change to the view on the
motion's raw output, its smoothing and thresholds at 0 (`z.smooth`, `xy.threshold`,
`z.threshold`), so a later stage's filters do not hide it.

### Recordings gone

A table measured on a recording no longer on disk is not reproducible, and its stage is measured again on a
recording that is when the stage is next worked on. The recordings gone, marked "(gone)" where a document names
them: stillslowfast (`20261103-184710`), standmoves (`20261103-215324`), blocky (`20261111-091147`), and the P800
recording `20261111-123241`. Captures of the first three remain in `temp/depth_velocity`, at 20 of the camera's
50 frames a second. The recordings on disk are in [MOTION.md's settings](MOTION.md#the-settings).

## The two systems

| System  | Velocity | Motion                                          | Bridge      | Fluid            | Without depth                   | With depth                                         |
|---------|----------|-------------------------------------------------|-------------|------------------|---------------------------------|----------------------------------------------------|
| 2D flow | x, y     | motion on the image plane                       | `bridge_2d` | 2D Navier–Stokes | its normal case                 | depth is not wired; the system never reads it      |
| 3D flow | x, y, z  | motion on the image plane and toward the camera | `bridge_3d` | 3D Navier–Stokes | z is 0, and so is the fluid's w | z from the depth velocity; the fluid takes it as w |

The camera is the other axis. A 2D camera gives an image and a player mask; a 3D camera gives
those and a depth image on the same view. Every combination is a wiring, not a code path:

| Camera | 2D flow                 | 3D flow                              |
|--------|-------------------------|--------------------------------------|
| 2D     | image, mask             | no z position, so nothing goes in ([FLOW_PLAN.md](FLOW_PLAN.md#parked)) |
| 3D     | image, mask; depth idle | image, mask, depth; z and w measured |

## Terms

| Term                 | Means                                                                                                                                                                                                               | In code                                                                                       |
|----------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| flow                 | the domain: everything from the camera's motion to the fluid                                                                                                                                                        | `modules/flow`                                                                                |
| motion               | the stage that measures a velocity field from two images: the optical flow                                                                                                                                          | `motion/`, `LucasKanadeFlow`, `LucasKanadeFlow2D`, `LucasKanadeFlow3D`                           |
| bridge               | the stage that turns the measured velocity into what the fluid injects: the boundary, and in 3D the body force                                                                                                      | `bridge/`, `bridge_2d/`, `bridge_3d/`                                                                    |
| lowpass, bandpass    | the bridges' two filters on the motion: one trail, and the band between a fast and a slow trail                                                                                                                     | `VelocityLowpass`, `VelocityBandpass`, groups `lowpass`, `bandpass`                           |
| reading              | what a bridge filter makes from the motion, as a velocity (widths/s) and as an acceleration (widths/s²): trail, change, start, bow, stop, wake                                                                      | `Change`, `MixSettings`                                                                       |
| boundary             | how the body goes in: what the water is dragged toward, a velocity, with the density and the temperature held at the body; named in descriptions, the outputs by what the fluid gets                               | outputs `velocity`, `density`, `temperature`, a group each                                    |
| body force           | how an acceleration goes in: the Navier–Stokes force term, added × dt; named in descriptions                                                                                                                       | output `acceleration`, its group                                                              |
| expansion            | a source of volume: where the water swells, a presence the 3D fluid makes its divergence from, at a rate in 1/s                                                                                                     | `expansion`, group `expansion`; `expansion.rate`, `add_expansion`                             |
| region               | the pixels around one, which tell a part of the body changing speed from a limb arriving or leaving                                                                                                                 | `start_region_size`, `stop_region_size`, `*_region_weight`                                    |
| injection            | one bridge output as one fluid takes it, at its weight                                                                                                                                                              | `Injection`                                                                                   |
| fluid                | the Navier–Stokes simulation; its density is the show                                                                                                                                                               | `fluid_2d/`, `fluid_3d/`, `Fluid2D`, `Fluid3D`                                                |
| composite            | the 3D fluid's look: how its density volume is marched into the output                                                                                                                                              | `CompositeSettings`, group `composite`                                                        |
| carrier              | what carries the 3D fluid's density through its velocity: the density always, the fine density and particles where enabled                                                                                           | `DensityCarrier`, `Density`, `FineDensity`, `ParticleDensity`                                 |
| depth                | the camera's depth in metres, on the flow's view                                                                                                                                                                    | `DepthView`                                                                                   |
| depth velocity       | the z of the 3D flow: the depth change along the x/y displacement, in view widths per second                                                                                                                        | `DepthVelocity`, `DepthVelocitySettings`, group `depth_velocity`                              |
| z position           | where a pixel is in the box's depth, a share of it, 0 front to 1 back, from the player's depth range (the depth source's near to far); carried as itself times its weight, and the weight, so none is not the front | `z_position`, `TextureKind.Z_POSITION`                                                        |
| 2D flow, 3D flow     | a system: a motion layer and a bridge layer per camera, a fluid layer per show output                                                                                                                               | `Motion2DLayer` + `Bridge2DLayer` + `Fluid2DLayer`; `…3D…`                                    |
| 2D camera, 3D camera | an image and a mask; those and a depth image on the same view                                                                                                                                                       | `MotionInput` without / with `depth`                                                          |
| port                 | a stage's named texture with its kind (image, velocity, acceleration, scalar, z position) and the channels that hold its values; its input and output fields declare theirs, every component its own ([MONITOR.md](MONITOR.md)) | `Port`, `TextureKind`, `HasPorts`, `ports_of`, in `modules/flow`                              |
| monitor              | a layer that shows one port of its stage, picked on the panel, drawn only while a viewport shows it; its views in [MONITOR.md](MONITOR.md)                                                                          | `Monitor2DLayer`, `Monitor3DLayer`, `render.monitors.<stage>_0`, `<stage>_1`                              |

"bridge" is ofxFlowTools' word (`ftVelocityBridge`, `ftDensityBridge`, `ftTemperatureBridge`);
it says where the stage sits; the table says what it does.

A thing that exists in 2D and 3D carries `2D` or `3D` in its class name, right after the noun it
qualifies, and `_2d` or `_3d` in its package name; the packages lie flat in `modules/flow`, one
per stage and dimension, each its layer's name in lower case (`Bridge3DLayer`, `bridge_3d`), and
`modules.flow` exports every class by name.
A stage's key in an app's settings and its `Layers` entry are the stage's name: `motion`,
`bridge`, `fluid`.

## The domain and L

The domain is the area the flow simulates. The app owns it: it sets its shape once, `Domain` (its width over its
height; 9:16 in deep_flow and low_flow), and passes it by constructor to every stage as fixed structure, the
textbook's domain apart from its grids (Bridson; Ferziger and Perić). The view cuts its window to the domain's
shape. Each stage is a grid on the domain: its pixel size is resolution only, on the settings' 32-step, its cells a
hair off square where the sizes are (dx = Lx / nx, dy = Ly / ny), and it measures from the domain's shape, never from
its own pixels.

L, the characteristic length: the shorter side of the flow's domain; z is a length in L, never L itself. Every
length is in L, as in Re = U·L/ν: a speed in L/s, an acceleration in L/s², a viscosity in L²/s; so a setting means
the same in portrait and in landscape. The 3D fluid's box is the domain's sides in L, `depth_ratio` L deep;
`pressure.reach` is a share of the box's longest side.

## The stages and their layers

The design follows the light renderer (`apps/white_space/light/`): a stage's input is one
`@dataclass` built for it each tick, its output one `@dataclass` of its own textures, an abstract
layer with a template method holds what the two kinds share, and each kind is a subclass. One
layer per stage, so the layers are the packages. Above the three abstract layers, `StageLayer`
states what a stage is: an input, an output that carries its ports, and a reset. Only the
interface is shared: the templates differ, the motion running per camera frame and the bridge and
fluid per tick. Inputs have no common base, since each stage reads its own fields and nothing takes
any stage's input.

### Inputs and outputs

Each stage takes one input dataclass and gives one output dataclass. Both hold values only: textures and
numbers, never an output; the fluid's input holds its injections as a list of `Injection`, each values.
The app's wiring pass builds each input new every tick, copying into it what the stage reads from the
output of the stage before and from the camera layers, and sets it on the layer before the render loop.
The output holds the stage's textures, allocated once, and the layer hands it out as `output`; an output
is a stage's only way out, and the next stage reads its fields by name. A texture field declares its kind
on the field (`velocity: Annotated[Texture, TextureKind.VELOCITY]`), in inputs and outputs alike
(`ports_of`), and every component that owns textures names them once with their kinds in its `ports`
(`HasPorts`): `FlowBase` its `input` and `output`, a subclass its others. A stage names its components
once (`_components`), by their settings group, and its `ports`, what the monitors show, is one list in
the order the data runs, the prefix its group, as a frame debugger lists a render's passes: `input.*`
first, each component's in the order the stage runs them (`lowpass.trail`, `bandpass.fast`, `xy.solve`,
`z.estimate`), `output.*` last; `input` and `output` name the same textures as the components, not copies.
The dotted path is the step, which the monitor's path select shows as one list, a step expanding in place. A texture not
allocated is left out, so a part the stage does not run gives none. Not by
reflection over attributes: it would find the FBOs, not their kinds, and a swap's back buffer would be a
port too. A layer's `texture` stays what it draws, read by the composite. The layers hold no reference to
each other, and no input knows an output's type. A field is named with the same noun for the same kind of
thing, in every input.

A texture field holds the `Fbo`, `SwapFbo` or `Tensor` object itself; a swap is its current
buffer, and its `back` is the other one, read inside the pass that writes the current and never
kept, since the two trade places at the next swap. `FlowBase` hands out its `SwapFbo`s for the
same reason. That is what lets an input be built before the render loop: the object named in it
is the one the stage before writes into during the loop, so the next stage reads this tick's
result. Values that are not textures (`timestamp`, `dt`, the weight) come from the app, never from
an output, or they would be the tick before's.

| Stage   | Input `@dataclass`, built by the app each tick                                                                                                                                                                                                                                                                                                                                                     | Output `@dataclass`, the stage's textures                                                                                                                                                                                                                                                                                                                                                                                                                                  |
|---------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| color   | `ColorInput`: `image`, the view's picture; `mask`, the player's; `timestamp`, the capture's; `made`, what the view made them from | `ColorOutput`: `color`, the density's color, premultiplied by its alpha, the coverage ([COLOR.md](COLOR.md)) |
| motion  | `MotionInput`: `image`, the picture the velocity is measured on by its brightness; `timestamp`, the capture time of the camera frame `image` holds, the frame's identity; `dt`, the render tick's; `depth`, a `DepthView` or `None`; `mask`, or `None`, each pixel's weight | `MotionOutput`: `velocity` (x, y, z), weighted by `mask` with the 3D flow's `use_mask`; z is 0 without depth; `z_position`, the body's now, the 3D motion's, or `None`                                                                                                                                                                                                                                                                                                       |
| bridge  | `BridgeInput`: `velocity`, from the motion output; `dt`; `image`, or `None`, the picture whose RGB colors the density, the color stage's; `mask`, or `None`, a share of the amounts; `z_position`, the motion's, the 3D's, or `None`                                                                                                                                                                                | `BridgeOutput`, what the fluid injects ([BRIDGE_3D.md](BRIDGE_3D.md#the-mix)): the boundary, `velocity`; `density`, the amount; `color`, its color, RGBA premultiplied by its coverage; `temperature`; the body force, `acceleration`, `None` while it gives none; the `expansion`, a source of volume, or `None`; where each goes in depth, the 3D bridge's: each output's `_z_position`, mixed from its readings' as its amount is ([BRIDGE_3D.md](BRIDGE_3D.md#the-z-positions))                                                                                                                                 |
| fluid   | `FluidInput`: `dt`, and `injections`, a list of `Injection`: the outputs of one bridge output and their z positions, with `weight`, 0 to 1, the injection's share of the fluid's velocity, density and temperature, as a layer's weight in the light renderer's mix, and `color`, the color the 2D fluid gives the injection's density at its output; the app builds one injection per bridge it wants in that fluid | `FluidOutput`: `density`, the show, which the composite draws as the layer's `texture`                                                                                                                                                                                                                                                                                                                                                                                     |
| monitor | `MonitorInput`: `ports`, every stage's ports keyed by stage; the monitor picks by its own `stage` and `texture`                                                                                                                                                                                                                                                                                    | none: it draws                                                                                                                                                                                                                                                                                                                                                                                                                                                             |

Two clocks. The motion layer measures once per camera frame ([MOTION.md](MOTION.md#when-it-measures)),
between two camera frames, so its interval comes from `timestamp` (`camera_frame_interval`, `motion_layer.py`),
held to half to twice the expected frame interval, 1 / the camera's set frame rate (the motion settings'
`fps`, shared from the app's `input_fps`). The range is fixed, not learned from the gaps, so a burst of
frames a few ms apart while the camera comes up to speed is held once and does not carry into the frames
after it; `dt` is the fallback for a source without stamps or frame rate. The bridge and the fluid run
per render frame, so they step on `dt`, the tick's measured length, which the app holds to at most twice
the mean tick (`hold_tick`, `time_step.py`): a stall counts as one long frame and the rest is dropped, as
a capture gap is held to twice the expected frame interval. The fluid's `TimeStep` smooths it over
`fps_smoothing`; a raw per-frame dt looks jittery in the sim **(site fact)**.

A tick without a new camera frame measures nothing: the motion output holds what the last pair
of frames gave, the tick's `dt` adds to the interval the next measurement covers, and the bridge
and the fluid run as on any tick, on the held velocity. A velocity held between samples and
integrated at the render rate is the right reading of it: the motion continues until the next
pair says otherwise, and the stamps keep the magnitude per second right whether a frame took one
tick or two. The bridges are filters in time (their trails decay by `decay_weight(dt, smooth)`,
the lowpass's advect carries it by velocity × dt), so a held velocity
stepped every tick on `dt` is the same filter sampled finer. Between two 50 fps frames the render
takes one or two 60 Hz ticks, so one frame's integral of the held velocity is 17 or 33 ms worth
instead of 20; the mean is right, and the trails and the fluid smooth it **(deduction)**.

The render runs on the display's vsync (`WindowManager._render_loop`, `swap_interval(1)`); the
camera runs at 50 fps, the mains rate **(site fact)**, against a 60 Hz display. The board holds
one latest capture per camera (`PerceptionFrameStoreMixin.set_perception_frame`), which `PerceptionImageLayer.update`
takes once per tick. At these rates every frame gets a tick of its own and none is lost; a frame
waits for the next vsync, up to one 60 Hz tick, before it is measured. That wait is a limit of
the design: every stage runs on the render tick, so measuring on arrival, on a thread and GL
context of its own, would move the wait to the bridge, and the screen still shows at vsync.

### The layers

| Class                                                              | Role                                                                                  |
|--------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| `StageLayer[I, O]` (ABC)                                           | what a stage is: an input, an output carrying its ports, its parts, a reset           |
| `ColorLayer`                                                       | `StageLayer[ColorInput, ColorOutput]`: on `DensityColor`, made again on a new view    |
| `MotionLayer` (ABC)                                                | `StageLayer[MotionInput, MotionOutput]`: measures on a new camera frame               |
| `Motion2DLayer`, `Motion3DLayer`                                   | on `LucasKanadeFlow2D`; on `LucasKanadeFlow3D`                                        |
| `BridgeLayer` (ABC)                                                | `StageLayer[BridgeInput, BridgeOutput]`: follows the velocity, runs the bridges       |
| `Bridge2DLayer`, `Bridge3DLayer`                                   | on `Bridge2D`; on `Bridge3D`                                                          |
| `FluidLayer` (ABC)                                                 | `StageLayer[FluidInput, FluidOutput]`: injects, then steps; its `texture` is the show |
| `Fluid2DLayer`, `Fluid3DLayer`                                     | on `Fluid2D`; on `Fluid3D`                                                            |
| `Monitor2DLayer`, `Monitor3DLayer`                                 | shows one port of one stage, while shown, flat or in 3D too; not a stage              |
| `MotionLayerSettings`, `BridgeLayerSettings`, `FluidLayerSettings` | the stages' base settings, each a `StageLayerSettings`                                |

`StageLayer`: `set_input(I)` before the render loop; `output: O`, a `StageOutput`, whose fields with
a kind are its ports; `_components()`, the parts by group name; `ports`, input, parts, output;
`reset()`, from rest; `update()` takes a reset the panel's `reset` button asked for, on the render
thread, then runs `_update()`. It unbinds the button in `deallocate()`.

`MotionLayer`'s `_update()` is the template method: `_measure` on a new frame. It holds the allocate
and resize pattern; the flow runs at `settings.width` by `settings.height`, and it draws nothing. The
2D flow's velocity is per frame, not per second, and it reads no mask, until the 2D flow moves to the
Lucas–Kanade solve.

`BridgeLayer`'s `_update()`: `_bridge` the input's velocity into velocity, density and temperature, the
density's color first: the color stage's image copied as it comes, in both bridges; the density goes out as its
amount and its color apart. `Bridge2DLayer` and `Bridge3DLayer` turn the `BridgeInput` into
`Bridge2D.update`'s and `Bridge3D.update`'s arguments and their outputs into the `BridgeOutput`
([BRIDGE_2D.md](BRIDGE_2D.md), [BRIDGE_3D.md](BRIDGE_3D.md)), as
`Fluid3DLayer` does with `Fluid3D`. The bridges' filters run at the velocity's size and their outputs at
`settings.width` by `settings.height`; the layer follows both. It draws nothing.

`FluidLayer`'s `_update()`: `_inject` each injection's velocity, density and temperature at its
weight, then `_step(dt)`. It knows injections, not cameras, and reads no poses; the stage's reset is
the fluid's only one. `Fluid2DLayer` takes each injection as the 3D does, on the plane: the velocity dragged
toward, the acceleration added × dt, the density blended in with its color, the temperature dragged toward, the
expansion into the projection (`Fluid2D.drag_velocity`, `add_acceleration`, `add_density`, `add_temperature`,
`add_expansion`, each its own fragment shader); it draws the density's picture, RGB premultiplied, through its
LUT at its panel's blend.
`Fluid3DLayer` drags the fluid toward the velocity, the boundary, adds the acceleration, the body force, ×
dt and drags it toward the density, the color times the amount, and the temperature, each velocity's z as the volume's w (its
sign turned: w points away from the viewer); how the fluid takes each is in
[FLUID_3D.md](FLUID_3D.md).

`Monitor2DLayer` (`Monitor3DLayer` with volumes and the mouse): `set_input(MonitorInput)`; `update()` keeps the panel's list of the chosen stage's
port names (`names`, the options of `texture`); `draw()` renders the port once per tick, however
many panels show it, by its kind or by `view`, and nothing while not shown; its views and settings
are in [MONITOR.md](MONITOR.md). It is not a stage: it has no output and no `reset`.

The stages' settings: `reset`, first on every stage's panel; then each stage's own switches (the 3D
motion's and the 3D fluid's `guard`, [FLUID_3D.md](FLUID_3D.md#the-guard); the fluid's `advection`,
`wall` and `slip_time`), then its working size, `width` and `height` (the 3D fluid's `depth` after
them), which each stage declares itself. The motion's is the size its flow runs at, the bridge's the
size it writes its outputs at (its filters follow the velocity's size), the fluid's its simulation
grid (its density is at the size the app allocates). On the fluid layer `blend_mode`. A layer whose
stage runs one component is that component's settings too (`Motion2DLayerSettings` is a
`LucasKanadeFlow2DSettings`, `Motion3DLayerSettings` a `LucasKanadeFlow3DSettings`, `Bridge2DLayerSettings` and
`Bridge3DLayerSettings` a `BridgeSettings`, the fluid layers' a `Fluid2DSettings` and a `Fluid3DSettings`), so the component's
fields and groups sit on the stage's panel (the bridges': `filters`, with `lowpass` and `bandpass`;
then one per output, each with its mix: `velocity`, `acceleration`, `density`, `temperature`,
`expansion`); the 2D bridge layer, running several bridges, holds them in groups. No `draw_mode`,
`visualization`, `stage`, `max_players` or `fps`: the stages draw nothing, read no poses and take
`dt` from their input.

The apps' render is a layer graph of `LayerBase` layers updated by one loop calling `update()`
on each (`apps/deep_flow/render/deep_flow_render.py`, `apps/hd_trio/render/hd_trio_render.py`). hd_trio builds a motion and a
bridge input per camera and a fluid input per fluid layer in a wiring pass before the loop
(`_wire_flow`), which `UPDATE_LAYERS` orders motion, bridge, fluid. deep_flow runs its stages per
perception frame: each tick it takes the frames that came since the last (`take_perception_frames`) and runs each,
in order, through the view stage, the color stage, the motion and the bridge, each input built right before its
stage (`_run_perception_frame`), the bridge stepping over the time since the frame before; a tick without
a frame runs none of them, and the fluid, which steps every tick, gets its input right before it
runs. With two frames in one tick the 3D bridge hands the fluid, per pixel, the density, its color and the
temperature of the frame with the larger amount (`FrameMax`), the rest the newest's. Which
layers feed the inputs is app policy: hd_trio wires fixed layers, measures on its centered mask,
gives each bridge the centered foreground as the picture behind its density and temperature, each
injection the camera's track color, and weights the own camera's injection by the player's motion
and another's by the cross-camera similarity times `similarity_scale`; deep_flow measures on the
view's image, gives the bridge the color stage's color, made from the view's image and mask, and takes the mask
from the view stage, its own layer (`apps/deep_flow/render/layers/view/`), every injection at full weight. Each of
its stages (capture, view, color, motion, bridge, fluid) has two monitors, their settings the render's
(`render.monitors.<stage>_0`, `<stage>_1`), the fluid's picture the show, a monitor of its own; a view's depth is drawn
in its colormap from its near to its far. Which viewports show a monitor, and in what order, is in
[RENDER.md](../render/RENDER.md#viewports).
The perception monitors (`render.monitors.perception_0`, `perception_1`) are simple ones, what the camera delivered: the perception
frame's color, its depth or both, and over them, each with its switch, the tracker's boxes (a player green, a lost player
red, no player grey), its enter (white) and stay (dashed white) areas with their smallest boxes, and a stage's pose. The pose's monitors (`render.monitors.pose_0`, `pose_1`)
draw a stage's pose in the view's window ([RENDER.md](../render/RENDER.md#the-pose-monitor)).

## Packages

| Package                                                  | Holds                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
|----------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `modules/flow/motion/`                                   | `LucasKanadeFlow`, the x/y solve with `LucasKanadeFlowSettings`; `LucasKanadeFlow2D`, composing it alone, with `LucasKanadeFlow2DSettings` (`use_mask`, `x_gain`, `y_gain`, `xy`); `LucasKanadeFlow3D`, composing it with `DepthVelocity`, with `LucasKanadeFlow3DSettings` (`use_mask`, the gains, `smooth_like_z`, `xy`, `z`); `DepthVelocitySettings`; `DepthView`; its document [MOTION.md](MOTION.md)                                                                                                                       |
| `modules/flow/bridge_2d/`                                | the 2D bridge: `Bridge2D` on the shared `Bridge`, its own 2D kernels (RG); its document [BRIDGE_2D.md](BRIDGE_2D.md)                                                                                                                                                                                                                                                                                                                                                                                                             |
| `modules/flow/bridge_3d/`                                | `Bridge3D` on the shared `Bridge`, its own 3D kernels with the z positions; its document [BRIDGE_3D.md](BRIDGE_3D.md)                                                                                                                                                                                                                                                                                                                                                                                                            |
| `modules/flow/color/`                                    | `DensityColor`, `DensityColorSettings`, the color stage's work; `white_balance.py`; its document [COLOR.md](COLOR.md)                                                                                                                                                                                                                                                                                                                                                                                                            |
| `modules/flow/fluid_2d/`                                 | `Fluid2D`, `Fluid2DSettings` with the grid and one group per concern, as the 3D's; `shaders/`; its document [FLUID_2D.md](FLUID_2D.md)                                                                                                                                                                                                                                                                                                                                                                                           |
| `modules/flow/fluid_3d/`                                 | `Fluid3D`, `Fluid3DSettings` with the box and one group per concern (`TimeSettings`, `CompositeSettings`, `ParticleSettings`, ...); the density's carriers (`DensityCarrier`: `Density`, `FineDensity`, `ParticleDensity`), `FieldAdvection`; `shaders/`; its document [FLUID_3D.md](FLUID_3D.md)                                                                                                                                                                                                                  |
| `modules/flow/shaders/`                                  | the shared fragment shaders, `AddBoolean` among them                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `modules/flow/time_step.py`, `modules/flow/wall_mode.py` | shared, as are `advection.py`, `pressure_solver.py`, `density_blend.py`, `drag.py` and `finite_guard.py` beside them                                                                                                                                                                                                                                                                                                                                                                                                             |
| `modules/flow/port.py`                                   | `Port`, `Ports`, `TextureKind`, `HasPorts`, `OnDemand`, `prefixed`, `ports_of`                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `modules/flow/visualization/`                            | the monitors' drawing: `Visualizer` (image, colormap, glyphs and histogram into one FBO), `Strip`, `Legend` with `log_axis.py`, `DrawnSize`, `ALL_CHANNELS`; a volume's `VolumeCube` with `CubeColor`, `VolumeGlyphs` and their `Orbit`, and `Cut`, `VolumeCut` for the strip and the scripts                                                                                                                                                                                                                                    |
| `modules/render/modules/flow/`                           | `color_layer.py` (`ColorInput`, `ColorOutput`, `ColorLayer`); `motion_layer.py` (`MotionInput`, `MotionOutput`, `MotionLayer`, `camera_frame_interval`), `motion_2d_layer.py`, `motion_3d_layer.py`; `bridge_layer.py` (`BridgeInput`, `BridgeOutput`, `BridgeLayer`), `bridge_2d_layer.py`, `bridge_3d_layer.py`; `fluid_layer.py` (`Injection`, `FluidInput`, `FluidOutput`, `FluidLayer`), `fluid_2d_layer.py`, `fluid_3d_layer.py`; `monitor_2d_layer.py` (`MonitorInput`, `Monitor2DLayer`, `Monitor2DLayerSettings`, `Monitor2DAdvancedSettings`, `FlowStage`, `MonitorView`, `Channel`, `GlyphSpacing`), `monitor_3d_layer.py` (`Monitor3DLayer`, `Monitor3DLayerSettings`, `Monitor3DAdvancedSettings`, `OrbitSettings`) |

Neither `fluid_2d` nor `fluid_3d` imports the other. The settings group of each fluid is `fluid`.
`motion/` has no `_2d` and `_3d` packages because its 3D flow is its 2D flow plus z:
`LucasKanadeFlow3D` composes `LucasKanadeFlow` and `DepthVelocity`, where the bridges and the
fluids are two implementations. The visualization is shared because it is not a stage: a monitor
draws the port it is given by its channels, whatever the stage: arrows of a 2-channel velocity
are 2D and of a 3- or 4-channel one 3D (`Visualizer.process_glyphs`).
The shader loader finds a shader's source by its `.py` module name beside it
(`modules/gl/shader/shader.py`), so moved shaders need no edit.

## The input's cadence

Every camera frame is to reach the motion at the camera's cadence, the motion measuring one capture per
frame; the motion's `avg_fps` shows it. How a frame gets there, thread by thread, and what costs frames are in
[INPUT_THREADS.md](INPUT_THREADS.md).

## Constraints

- Each pipeline stage is one package and one layer; a 2D and a 3D version of a stage sit side by
  side inside the package. Nothing is grouped by app or by camera.
- The 2D system measures on the Lucas–Kanade solve as the 3D does (`LucasKanadeFlow2D`), its velocity in widths/s,
  gated by the mask, bridges on its own kernels as the 3D does (`Bridge2D`), and its fluid takes the 3D's inputs,
  its velocity in widths/s, its advection and projection in widths (`Fluid2D`). hd_trio runs its own copy of the gradient flow (`apps/hd_trio/flow`).
- The fluid knows injections, not cameras. Both fluids take the density colored by the bridge, any number of
  injections; hd_trio runs its own copy of the 2D fluid, its injections apart in the density's channels.
- The inputs and outputs are the contract and the base classes hold the two kinds to one shape;
  there are no `Protocol`s for the boundaries. Shared code lives in the base, never in a shared
  concrete class.
- The optical flow classes are GL but no `LayerBase`: the motion layer holds one, and the
  comparison scripts run one on saved frames with no render loop
  (`scripts/depth_velocity_compare.py`).
- The image, the mask and the depth come pushed in the inputs: a GL texture lives on the render
  thread and is not board data. The layers read nothing from the board; the app's wiring pass
  reads the pose frames there for the weights.
- A layer has no change flag: a source layer's `timestamp`, the capture time of the frame it holds, says
  whether it holds a new one, and `None` that it holds none yet: a stage that compares frames over time
  counts only frames with a capture time, and one that only draws may draw black. `MotionInput.timestamp`
  tells the motion layer, and the view stage (`ViewInput.timestamp`) the same way.
- The time step has one transport: the app hands the tick's `dt` in the inputs, and the fluid's
  `TimeStep` smooths it over `fps_smoothing`, or steps fixed at `fixed_fps`. No `fps` or
  `step_fps` field: runtime data stays off the settings.
- A slow frame never gives the fluid more work. Its step is at most 1/20 s (`MAX_STEP`), so a
  slower frame runs the fluid slower than real time and nothing moves further in one step; the
  pressure solve takes its `iterations` at any step, since the grid sets what it needs; the
  viscosity takes its `viscosity.iterations` at a 60 fps step and fewer at a shorter one, never more
  (`viscosity_iterations`). Iterations growing with the step would keep a dropped frame rate down:
  at 4 fps, 15 times the work per frame **(deduction)**.
- The output is 4K, 2160 × 3840 (deep_flow's settings file). Every frame runs the same passes, whatever
  its content: no pass is skipped for what a frame holds, and nothing is read back from the GPU to
  decide one.
- The stages draw nothing; the monitors draw, only while shown, once per tick. A port's kind says
  how it is drawn when nothing else is asked; the monitor's `view` overrides it.
- The 3D fluid layer runs the 3D fluid only. Comparing the two fluids on one input means both
  systems wired in one app.
- An outside source gates an input through its weight: every injection carries `weight`, 1 by
  default, and the app sets it from whatever it reads (hd_trio: the pose's motion and the
  cross-camera similarity). The fluid never knows why.
- A multiplier on an input is a `gain` (each fluid's gains in `input`, one per bridge output); a 0 to 1 share in
  a mix is a `weight`. The gains sit at the two ends: the motion's
  `x_gain`, `y_gain`, `z_gain` say how much of each axis is the body's motion, the fluid's how strongly the
  water takes it; the bridge has none **(site fact)**, it translates and holds; the density's sinking along gravity
  in the buoyancy is each fluid's `density.sink`.
- `modules/render/modules/flow/tests/test_flow_systems.py` loads each app settings file into its system's stage
  settings and fails on an unknown key, and fails on a field of the flow's settings that no code
  in `modules/flow` or `modules/render/modules/flow` names: such a field is dead **(deduction)**.
- `modules/render/modules/flow/tests/test_stage_layer.py` checks, without GL, that a reset button asks and the
  stage's next update resets once before it runs, and asks nothing after `deallocate`.
