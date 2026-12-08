"""Deep Flow render — split-view layer graph with the 3D flow: view, color, motion, bridge and the volumetric fluid."""

from enum import Enum
from threading import Event
from typing import Callable, cast

from OpenGL.GL import GL_RGBA16F, GL_RGBA, glViewport

from modules.gl import GpuTimer, Shader, BlendState, clear_color, Texture, shaders
from modules.window import MouseButton, Render
from modules.video import ScreenRecorderSettings
from modules.flow import DepthView, Domain, Port, hold_tick
from modules.perception import PerceptionFrame, PlayerGates
from modules.pose import SCALAR_FEATURES
from modules import render
from modules.utils import Color, Rect, Point2f, fit

from ..board import RenderBoard
from modules.settings import BaseSettings

from ..settings import FlowSettings, Monitor, RenderSettings, Stage, ViewportsSettings, DeepFlowWindowManagerSettings
from .layers import ViewInput, ViewOutput, ViewLayer
from .chain import ChainLayers, Size, TICK_LAYERS, PERCEPTION_FRAME_LAYERS, MONITORS, size_of, layers_of, shape_of


OUTPUT_WIDTH: int = 1080
OUTPUT_HEIGHT: int = 1920
DOMAIN: Domain = Domain(9 / 16)     # the area the flow simulates, portrait; every stage is a grid on it

# The flow stages' flat monitors: each kind's place in the chain and the stage it shows
FLAT_MONITORS: dict[Monitor, tuple[ChainLayers, render.FlowStage]] = {
    Monitor.VIEW:   (ChainLayers.view_monitor, render.FlowStage.VIEW),
    Monitor.COLOR:  (ChainLayers.color_monitor, render.FlowStage.COLOR),
    Monitor.MOTION: (ChainLayers.motion_monitor, render.FlowStage.MOTION),
    Monitor.BRIDGE: (ChainLayers.bridge_monitor, render.FlowStage.BRIDGE),
}

BORDER: Color = Color(0.4, 0.4, 0.4)    # the border around each layer in the main window, so a black layer shows
BORDER_WIDTH: float = 2.0       # px


class DeepFlowRender(Render):
    def __init__(self, board: RenderBoard, settings: RenderSettings, viewports: ViewportsSettings, flow: FlowSettings, window: DeepFlowWindowManagerSettings, recorder_settings: ScreenRecorderSettings, screen_recordings: str,
                 gates: Callable[[], PlayerGates], num_cams: int = 1, max_players: int = 1) -> None:
        """`viewports` are the viewports' and the monitors' settings; `flow` is the flow chain's settings; `recorder_settings` the screen recorder's, `screen_recordings` the folder its recordings go to;
        `gates` the player selector's, whose areas the perception monitor shows."""
        super().__init__(window)
        self.window: DeepFlowWindowManagerSettings = window
        self.max_players: int = max_players
        self.num_cams: int = num_cams
        self.settings: RenderSettings = settings
        self.flow: FlowSettings = flow

        self.frozen_board: render.FrozenBoard = render.FrozenBoard(board, Stage, SCALAR_FEATURES, num_cams)     # what it reads the board through

        self.L: dict[ChainLayers, dict[int, render.LayerBase]] = {layer: {} for layer in ChainLayers}

        for i in range(self.num_cams):
            self.L[ChainLayers.perception_image][i] =               render.PerceptionImageLayer()
            self.L[ChainLayers.perception_depth][i] =               render.PerceptionDepthLayer()

            # The stages
            self.L[ChainLayers.view][i] =                        ViewLayer(           flow.view, DOMAIN)
            self.L[ChainLayers.color][i] =                       render.ColorLayer(          flow.color)
            self.L[ChainLayers.motion][i] =                      render.Motion3DLayer(       i, flow.motion, DOMAIN)
            self.L[ChainLayers.bridge][i] =                      render.Bridge3DLayer(       flow.bridge, DOMAIN)
            self.L[ChainLayers.fluid][i] =                       render.Fluid3DLayer(        flow.fluid, DOMAIN)

        # What the viewports show: a monitor per layer placed in a viewport, made on the tick it is placed
        self._gates: Callable[[], PlayerGates] = gates
        self.viewports: render.Viewports = render.Viewports(viewports, self._make_monitor)

        # The viewports' panels, in the grid that shows what they hold largest
        self._window_size: tuple[int, int]                  # window 0's, from allocate on
        self._panel_aspect_ratios: list[float] = self._read_panel_aspect_ratios()
        self.subdivision: render.Subdivision                # made in allocate, at window 0's size

        # The length of each tick, the flow's dt, held to twice the mean tick (`hold_tick`)
        self._tick_mean: float | None = None
        self._dt: float = 1.0 / 60.0

        # A reset asked for from another thread, applied at the next update on the GL thread
        self._reset_fluid: Event = Event()

        self._view_timer: GpuTimer = GpuTimer("GPU view")
        self._view_size: tuple[int, int] = (0, 0)       # the view layers' size: the motion's, set in allocate

        # The fluid's input, built right before it runs, from what ran before it this tick
        self._wirings: dict[ChainLayers, Callable[[], None]] = {
            ChainLayers.fluid: self._wire_fluid,
        }

        self._perception_frame_timestamps: dict[int, float] = {}     # each camera's frame run last

        # The border around each layer in the main window
        self._border: shaders.StrokeRect = shaders.StrokeRect()

        # The mouse in the main window drives the monitors' volume views: a drag that starts anywhere goes to
        # every monitor, so a stage's two keep one angle and one layer (nothing else in the main window takes it)
        self._drag: tuple[MouseButton, float, float] | None = None     # the button held and where the cursor was
        self._dragged: bool = False
        self.input.add_mouse_button_callback(self._on_mouse_button)
        self.input.add_mouse_move_callback(self._on_mouse_move)
        self.input.add_mouse_scroll_callback(self._on_mouse_scroll)

        # The screen recording: the output's viewport, or the main window
        self.screen_recording: render.ScreenRecordingCompositor = render.ScreenRecordingCompositor(recorder_settings, screen_recordings)

    def _make_monitor(self, kind: Enum, settings: BaseSettings) -> render.Monitor:
        """A monitor of `kind` on `settings`, a layer per camera; the final picture is the chain's fluid layer."""
        cams: range = range(self.num_cams)
        match Monitor(kind):
            case Monitor.PERCEPTION:
                return render.Monitor(place=ChainLayers.perception_monitor, layers={
                    i: render.PerceptionMonitorLayer(i, self.frozen_board, cast(render.PerceptionImageLayer, self.L[ChainLayers.perception_image][i]),
                                                     cast(render.PerceptionMonitorSettings, settings), self._gates,
                                                     depth=cast(render.PerceptionDepthLayer, self.L[ChainLayers.perception_depth][i]),
                                                     depth_range=self.flow.view.crop) for i in cams})
            case Monitor.FINAL:
                return render.Monitor(place=ChainLayers.fluid, layers=self.L[ChainLayers.fluid], owned=False)
            case Monitor.FLUID:
                return render.Monitor(place=ChainLayers.fluid_monitor, layers={
                    i: render.Monitor3DLayer(render.FlowStage.FLUID, cast(render.Monitor3DLayerSettings, settings)) for i in cams})
            case Monitor.TIME_SERIES:     # the board's series, one for all cameras
                return render.Monitor(place=ChainLayers.time_series, layers={
                    0: render.TimeSeriesLayer(self.frozen_board, cast(render.TimeSeriesLayerSettings, settings))})
            case Monitor.POSE:
                return render.Monitor(place=ChainLayers.pose_monitor, layers={
                    i: render.PoseMonitorCompositor(i, self.frozen_board, cast(render.PoseMonitorSettings, settings), self.settings.colors) for i in cams})
            case flat:
                place, stage = FLAT_MONITORS[flat]
                return render.Monitor(place=place, layers={
                    i: render.Monitor2DLayer(stage, cast(render.Monitor2DLayerSettings, settings)) for i in cams})

    def _monitor_layers(self) -> list[tuple[ChainLayers, render.LayerBase]]:
        """The monitors' own layers with their places; the final picture's layer is the chain's."""
        return [(ChainLayers(monitor.place), layer) for monitor in self.viewports.monitors.values() if monitor.owned
                for layer in monitor.layers.values()]

    def _follow_viewports(self) -> None:
        """The viewports' stacks as their lists have them: a monitor placed since the last tick allocated, one whose
        layer was removed deallocated."""
        changes: render.ViewportChanges = self.viewports.update()
        for monitor in changes.removed:
            if monitor.owned:
                for layer in monitor.layers.values():
                    layer.deallocate()
        for monitor in changes.added:
            if monitor.owned:
                for layer in monitor.layers.values():
                    self._allocate_monitor_layer(ChainLayers(monitor.place), layer)

    def _allocate_monitor_layer(self, layer_type: ChainLayers, layer: render.LayerBase) -> None:
        """A monitor's layer at its size: a panel's, or the chain's (`_allocate_layer`)."""
        if size_of(layer_type) == Size.PANEL:
            layer.allocate(*self.subdivision.get_allocation_size('panels', 0), GL_RGBA)
        else:
            self._allocate_layer(layer_type, layer)

    def _make_layout(self) -> render.Subdivision:
        width, height = self._window_size
        aspect_ratios: list[float] = self._panel_aspect_ratios
        columns, rows = render.best_grid(aspect_ratios, width, height)
        aspect_ratio: float = render.grid_cell_aspect_ratio(aspect_ratios, columns, rows, width, height)
        panels = render.SubdivisionRow(name='panels', columns=columns, rows=rows, src_aspect_ratio=aspect_ratio, padding=Point2f(1.0, 1.0))
        return render.make_subdivision([panels], width, height, True)

    def _read_panel_aspect_ratios(self) -> list[float]:
        """The shape of each viewport's panel, the shape of its lowest monitor; the output's where there is none."""
        aspect_ratios: list[float] = []
        for viewport in self.viewports.panels:
            stack: list[render.Monitor] = self.viewports.stacks[viewport]
            width, height = self._monitor_size(stack[0]) if stack else (OUTPUT_WIDTH, OUTPUT_HEIGHT)
            aspect_ratios.append(width / height)
        return aspect_ratios or [OUTPUT_WIDTH / OUTPUT_HEIGHT]

    def _update_layout(self) -> None:
        """Rebuild the layout when a panel's shape has changed."""
        aspect_ratios: list[float] = self._read_panel_aspect_ratios()
        if aspect_ratios != self._panel_aspect_ratios:
            self._panel_aspect_ratios = aspect_ratios
            self.subdivision = self._make_layout()
            self.allocate_window_renders()

    def on_window_resize(self, window: int, width: int, height: int) -> None:
        if window != 0:
            return
        self._window_size = (width, height)
        self.subdivision = self._make_layout()
        self.allocate_window_renders()

    def allocate(self) -> None:
        self._window_size = self.window_size(0)
        self.subdivision = self._make_layout()
        self._view_size = (self.flow.view.width, self.flow.view.height)
        chain_layers = [(layer_type, layer) for layer_type, cam_dict in self.L.items() for layer in cam_dict.values()]
        for layer_type, layer in chain_layers + self._monitor_layers():
            self._allocate_layer(layer_type, layer)
        self.allocate_window_renders()
        self._border.allocate()
        self.screen_recording.allocate()
        Shader.enable_hot_reload()

    def _allocate_layer(self, layer_type: ChainLayers, layer: render.LayerBase) -> None:
        """A layer at its size in the chain; a panel-sized one waits for the panels' size (`allocate_window_renders`)."""
        size: Size = size_of(layer_type)
        if size == Size.LARGE:
            layer.allocate(OUTPUT_WIDTH * 2, OUTPUT_HEIGHT * 2, GL_RGBA16F)
        elif size == Size.VIEW:
            layer.allocate(*self._view_size, GL_RGBA16F)
        elif size == Size.OUTPUT:
            layer.allocate(OUTPUT_WIDTH, OUTPUT_HEIGHT, GL_RGBA16F)

    def allocate_window_renders(self) -> None:
        # Allocate the panel-sized monitors to the panels' size
        w, h = self.subdivision.get_allocation_size('panels', 0)
        for layer_type, layer in self._monitor_layers():
            if size_of(layer_type) == Size.PANEL:
                layer.allocate(w, h, GL_RGBA)

    def _follow_view_size(self) -> None:
        """Reallocate the view layers when the view's size changed."""
        size: tuple[int, int] = (self.flow.view.width, self.flow.view.height)
        if size == self._view_size:
            return
        self._view_size = size
        for layer_type in layers_of(Size.VIEW):
            for layer in self.L[layer_type].values():
                layer.deallocate()
                layer.allocate(*size, GL_RGBA16F)

    def deallocate(self) -> None:
        # the recording ends first: its encode finishes and frees its CUDA memory, then its GL objects go
        self.screen_recording.deallocate()
        for cam_dict in self.L.values():
            for layer in cam_dict.values():
                layer.deallocate()
        for _, layer in self._monitor_layers():
            layer.deallocate()
        self._border.deallocate()
        self._view_timer.deallocate()

    # ========== The mouse: the monitors' volume views ==========

    def _flow_monitors(self, monitors: list[render.Monitor]) -> list[render.Monitor2DLayer]:
        """The layers of the flow stages' monitors among `monitors`."""
        return [cast(render.Monitor2DLayer, layer) for monitor in monitors if monitor.place in MONITORS
                for layer in monitor.layers.values()]

    def _volume_monitors(self) -> list[render.Monitor3DLayer]:
        """The monitors with a 3D view, the ones the mouse moves."""
        return [monitor for monitor in self._flow_monitors(list(self.viewports.monitors.values())) if isinstance(monitor, render.Monitor3DLayer)]

    def _on_mouse_button(self, window: int, x: float, y: float, button: MouseButton, pressed: bool) -> None:
        """A press in window 0 starts a drag; a middle click that did not move resets the views."""
        if pressed and window != 0:
            return
        if pressed:
            self._drag, self._dragged = (button, x, y), False
            return
        if self._drag is not None and self._drag[0] == MouseButton.MIDDLE and not self._dragged:
            for monitor in self._volume_monitors():
                monitor.reset_view()
        self._drag = None

    def _on_mouse_move(self, window: int, x: float, y: float) -> None:
        if self._drag is None or window != 0:
            return
        button, last_x, last_y = self._drag
        for monitor in self._volume_monitors():
            monitor.drag(x - last_x, y - last_y, button)
        self._drag, self._dragged = (button, x, y), True

    def _on_mouse_scroll(self, window: int, steps: float) -> None:
        """A layer per step for every monitor, the final picture's density's layers; over window 0."""
        if window != 0:
            return
        for monitor in self._volume_monitors():
            monitor.scroll(steps, self.flow.fluid.depth)

    def reset_fluid(self) -> None:
        """Clear the optical flow, the bridges and the fluid volume at the next update; any thread."""
        self._reset_fluid.set()

    def update(self) -> None:
        if self.frame_interval > 0.0:
            self._dt, self._tick_mean = hold_tick(self.frame_interval, self._tick_mean)
        if self._reset_fluid.is_set():
            self._reset_fluid.clear()
            for layer_type in [ChainLayers.motion, ChainLayers.bridge, ChainLayers.fluid]:
                for layer in self.L[layer_type].values():
                    cast(render.StageLayer, layer).reset()

        self.frozen_board.set_frozen(self.settings.freeze_frame)
        self._follow_viewports()
        self._update_layout()
        self._follow_view_size()

        for motion in self.L[ChainLayers.motion].values():
            cast(render.MotionLayer, motion).write_rate(self.frame_timestamp)

        if self.screen_recording.playing:
            self._hold_output()
            return

        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
        seen: set[ChainLayers] = set()
        for layer_type in TICK_LAYERS:
            if layer_type in seen:
                continue
            if layer_type in PERCEPTION_FRAME_LAYERS:
                seen.update(PERCEPTION_FRAME_LAYERS)
                self._run_perception_frames()
                continue
            seen.add(layer_type)
            wiring: Callable[[], None] | None = self._wirings.get(layer_type)
            if wiring is not None:
                wiring()
            for layer in self.L[layer_type].values():
                layer.update()
        self._wire_monitors()
        self._wire_pose_monitors()
        for monitor in self.viewports.shown:
            if monitor.place not in TICK_LAYERS:
                for layer in monitor.layers.values():
                    layer.update()

    def _hold_output(self) -> None:
        """While the held take plays, the output waits: the camera frames are taken and dropped, and no layer works,
        so the fluid goes on where it stopped and the other windows keep its last picture."""
        for i in self.L[ChainLayers.view]:
            self.frozen_board.take_perception_frames(i)

    # ========== The flow's wiring ==========


    def _run_perception_frames(self) -> None:
        """Every frame since the last tick, each camera's in order, through the frame layers (`_run_perception_frame`).
        A tick without a frame runs none of them, so no stage works on a frame twice. With `freeze_frame` the
        frozen board gives none and only the view and the color run, on the last frame, made again when one of their
        settings changes."""
        for i in self.L[ChainLayers.view]:
            frames: list[PerceptionFrame] = self.frozen_board.take_perception_frames(i)
            if self.settings.freeze_frame:
                view = cast(ViewLayer, self.L[ChainLayers.view][i])
                view.update()
                self._run_color(i, view)
                continue
            for index, frame in enumerate(frames):
                self._run_perception_frame(i, frame, same_tick=index > 0)

    def _run_perception_frame(self, i: int, frame: PerceptionFrame, same_tick: bool) -> None:
        """One frame: its image and depth into GL, the view of it, the density's color from the view, the motion on
        the view's image, and the bridge stepping over the time since the frame before, the density's color the color
        stage's. `same_tick`: another frame in this tick, whose bridge outputs the fluid takes with the last's."""
        image = cast(render.PerceptionImageLayer, self.L[ChainLayers.perception_image][i])
        depth = cast(render.PerceptionDepthLayer, self.L[ChainLayers.perception_depth][i])
        view = cast(ViewLayer, self.L[ChainLayers.view][i])
        motion = cast(render.Motion3DLayer, self.L[ChainLayers.motion][i])
        bridge = cast(render.Bridge3DLayer, self.L[ChainLayers.bridge][i])

        image.set_perception_frame(frame)
        image.update()
        depth.set_perception_frame(frame)
        depth.update()
        view.set_input(ViewInput(image.texture, depth.texture, frame.timestamp, frame.image.frame))
        self._view_timer.begin()
        view.update()
        self._view_timer.end()
        color: render.ColorLayer = self._run_color(i, view)

        interval: float = render.camera_frame_interval(frame.timestamp, self._perception_frame_timestamps.get(i), self.flow.motion.fps, self._dt, self._dt)
        self._perception_frame_timestamps[i] = frame.timestamp
        self.set_drawn(frame.timestamp)
        output: ViewOutput = view.output
        motion.set_input(render.MotionInput(output.image, frame.timestamp, interval, output.depth, output.mask))
        motion.update()
        bridge.set_input(render.BridgeInput(motion.output.velocity, interval, color.output.color,
                                        mask=output.mask, z_position=motion.output.z_position, same_tick=same_tick))
        bridge.update()

    def _run_color(self, i: int, view: ViewLayer) -> render.ColorLayer:
        """The density's color from camera `i`'s view, made again when the view was or one of its settings changed."""
        color = cast(render.ColorLayer, self.L[ChainLayers.color][i])
        output: ViewOutput = view.output
        color.set_input(render.ColorInput(output.image, output.mask, view.timestamp, view.made))
        color.update()
        return color

    def _wire_fluid(self) -> None:
        """Each fluid's input, one injection per bridge, at full weight, with its camera's view span and depth range."""
        dt: float = self._dt
        bridges: dict[int, render.Bridge3DLayer] = {i: cast(render.Bridge3DLayer, layer) for i, layer in self.L[ChainLayers.bridge].items()}
        for _, _fluid in self.L[ChainLayers.fluid].items():
            fluid = cast(render.Fluid3DLayer, _fluid)
            injections: list[render.Injection] = []
            for i, bridge in bridges.items():
                output: render.BridgeOutput = bridge.output
                depth: DepthView = cast(ViewLayer, self.L[ChainLayers.view][i]).output.depth
                injections.append(render.Injection(output.velocity, output.density, output.color, output.temperature,
                                               output.acceleration,
                                               velocity_z_position=output.velocity_z_position,
                                               density_z_position=output.density_z_position,
                                               temperature_z_position=output.temperature_z_position,
                                               acceleration_z_position=output.acceleration_z_position,
                                               expansion=output.expansion, expansion_z_position=output.expansion_z_position,
                                               view_span=depth.view_span, near=depth.near, far=depth.far))
            fluid.set_input(render.FluidInput(dt, injections))

    def _wire_monitors(self) -> None:
        """The shown flow monitors' input, every stage's ports; each monitor shows its own stage's."""
        monitors: list[render.Monitor2DLayer] = self._flow_monitors(self.viewports.shown)
        if not monitors:
            return
        for i, _motion in self.L[ChainLayers.motion].items():
            if i not in self.L[ChainLayers.bridge] or i not in self.L[ChainLayers.fluid] or i not in self.L[ChainLayers.view]:
                continue
            ports: dict[render.FlowStage, dict[str, Port]] = {
                render.FlowStage.VIEW: cast(ViewLayer, self.L[ChainLayers.view][i]).ports,
                render.FlowStage.COLOR: cast(render.ColorLayer, self.L[ChainLayers.color][i]).ports,
                render.FlowStage.MOTION: cast(render.Motion3DLayer, _motion).ports,
                render.FlowStage.BRIDGE: cast(render.Bridge3DLayer, self.L[ChainLayers.bridge][i]).ports,
                render.FlowStage.FLUID: cast(render.Fluid3DLayer, self.L[ChainLayers.fluid][i]).ports,
            }
            for monitor in monitors:
                monitor.set_input(render.MonitorInput(ports))

    def _wire_pose_monitors(self) -> None:
        """The shown pose monitors' window, the view's."""
        for monitor in self.viewports.shown:
            if monitor.place != ChainLayers.pose_monitor:
                continue
            for i, layer in monitor.layers.items():
                cast(render.PoseMonitorCompositor, layer).set_window(cast(ViewLayer, self.L[ChainLayers.view][i]).window)

    # ========== Drawing ==========

    def draw(self, window: int, width: int, height: int) -> None:
        if window != 0:
            self._draw_output(width, height)
            return
        if self.screen_recording.playing:
            self._draw_screen_recording(width, height)      # the held take over the main window, the output waiting
            return
        if self.viewports.panels == [render.OUTPUT_VIEWPORT]:
            self._draw_output(width, height)      # the output alone, as on a second screen
        else:
            self._draw_panels(width, height)
        self._draw_screen_recording(width, height)

    def _draw_screen_recording(self, width: int, height: int) -> None:
        """The screen recording's tick, right after the main window is drawn: the output's monitors at their shapes."""
        sources: list[render.ScreenRecordingSource] = [render.ScreenRecordingSource(monitor.layers[0], *self._monitor_size(monitor))
                                                       for monitor in self.viewports.stacks[render.OUTPUT_VIEWPORT]]
        self.screen_recording.set_input(render.ScreenRecordingInput(sources, width, height, self.frame_timestamp))
        self.screen_recording.update()

    def _draw_panels(self, width: int, height: int) -> None:
        """Each viewport's panel, side by side or stacked."""
        background: Color = self.window.operator_background
        clear_color(background.r, background.g, background.b, 1.0)

        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)

        for index, viewport in enumerate(self.viewports.panels):
            rect: Rect = self.subdivision.get_rect('panels', index)
            self._draw_fit(self.viewports.stacks[viewport], rect.x, height - rect.y - rect.height, rect.width, rect.height, True)

    def _draw_output(self, width: int, height: int) -> None:
        """The output: its monitors in order, each fit to `width` × `height` at its own shape."""
        clear_color()

        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.ADD)

        self._draw_fit(self.viewports.stacks[render.OUTPUT_VIEWPORT], 0, 0, width, height)

        BlendState.pop()

    def _draw_fit(self, stack: list[render.Monitor], x: float, y: float, width: float, height: float, border: bool = False) -> None:
        """Draw each monitor of a viewport's stack into a GL rect (origin bottom left) at its own shape, centered; with
        `border`, a border around each."""
        if width <= 0 or height <= 0:
            return
        for monitor in stack:
            fit_x, fit_y, fit_width, fit_height = fit(*self._monitor_size(monitor), width, height)
            glViewport(int(x + fit_x), int(y + fit_y), int(fit_width), int(fit_height))
            monitor.layers[0].draw()
            if border:
                self._draw_border(fit_width, fit_height)

    def _draw_border(self, width: float, height: float) -> None:
        """A border around the current viewport, `width` by `height` pixels."""
        if width <= 0 or height <= 0:
            return
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
        self._border.use(Rect(0.0, 0.0, 1.0, 1.0), BORDER, BORDER_WIDTH / width, BORDER_WIDTH / height)
        BlendState.pop()

    def _monitor_size(self, monitor: render.Monitor) -> tuple[int, int]:
        """The shape `monitor` is drawn at: its shape layer's texture, the output's without one."""
        shape: ChainLayers | None = shape_of(ChainLayers(monitor.place))
        if shape is not None and 0 in self.L[shape]:
            texture: Texture = self.L[shape][0].texture
            if texture.allocated:
                return texture.width, texture.height
        return OUTPUT_WIDTH, OUTPUT_HEIGHT
