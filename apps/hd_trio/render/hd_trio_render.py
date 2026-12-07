"""HD Trio render — the chain for the 3-camera fluid installation: the 2D flow from the view on, the show and its monitors."""

from collections.abc import Callable, Sequence
from functools import partial
from threading import Event
from typing import cast

import numpy as np
from OpenGL.GL import GL_RGBA16F, GL_RGBA, GL_CLAMP_TO_BORDER, glViewport

from modules.gl import Shader, BlendState, clear_color, Texture, shaders
from modules.window import Render
from modules.board import HasFrames
from modules.camera import HasCameraStatus
from modules.flow import Domain, Port, hold_tick
from modules.perception import Crops, Masks, PerceptionFrame
from modules.pose import Frame, Similarity, AngleMotion, SCALAR_FEATURES
from modules.tracker import PlayerGates
from modules import render
from modules.utils import Rect, Point2f, Color, fit

from ..board import RenderBoard
from ..settings import FlowSettings, Monitor, MonitorsSettings, RenderSettings, ShowState, Stage, HdTrioWindowManagerSettings
from ..render_states import STATES, StateLayer
from ..intro_sequence import IntroSequencePlayer, SequenceDataProxy, FixedColorProxy
from .layers import ViewWindow, ViewInput, ViewLayer, TrackColorInput, TrackColorLayer, BoxImageLayer, MotionFadeFluid2DLayer
from .chain import ChainLayers, Size, CHAIN, CHAIN_MONITORS, MONITORS, TICK_LAYERS, size_of, shape_of


OUTPUT_WIDTH: int = 1080
OUTPUT_HEIGHT: int = 1920
DOMAIN: Domain = Domain(OUTPUT_WIDTH / OUTPUT_HEIGHT)   # the area the flow simulates, the centered view's; every stage is a grid on it

INTRO_STATES: tuple[ShowState, ...] = (ShowState.WHITE_POSE, ShowState.FLUID, ShowState.PRACTICE, ShowState.ENJOY_IN)    # the white example figure plays
FADE_TIME_STILL: float = 18.0   # s: the density's fade while the player stands still
FADE_TIME_RANGE: float = 14.0   # s: how much faster it fades at full motion
BORDER: Color = Color(0.4, 0.4, 0.4)    # the border around each panel in the operator's window, so a black layer shows
BORDER_WIDTH: float = 2.0       # px


class HDTrioRender(Render):
    def __init__(self, board: RenderBoard, settings: RenderSettings, flow: FlowSettings, window: HdTrioWindowManagerSettings,
                 sources: Sequence[HasCameraStatus], gates: Callable[[], PlayerGates], data_path: str = "") -> None:
        """`flow` is the flow chain's settings; `sources` the cameras, whose readings a monitor shows; `gates` the
        picker's, whose areas the perception monitor shows."""
        super().__init__(window)
        self.max_players: int = settings.max_players
        self.num_cams: int = settings.num_cams
        self.settings: RenderSettings = settings
        self.flow: FlowSettings = flow

        self.board: RenderBoard = board
        self.frozen_board: render.FrozenBoard = render.FrozenBoard(board, Stage, SCALAR_FEATURES, self.num_cams)     # what the layers read the board through

        self.L: dict[ChainLayers, dict[int, render.LayerBase]] = {layer: {} for layer in ChainLayers}
        self._states: dict[ShowState, list[StateLayer]] = {state: [] for state in STATES}
        self._similarity_scales: dict[int, float] = {i: 1.0 for i in range(self.num_cams)}    # each camera's cross-camera response, the show's

        # intro sequence overlay — shared objects must exist before the per-camera loop
        self._intro_proxy = SequenceDataProxy()
        self._intro_player = IntroSequencePlayer(settings.intro_sequence, self.num_cams, data_path=data_path)
        self._intro_color_proxy = FixedColorProxy(settings.intro_sequence)
        self._intro_geometries: dict[int, ViewWindow] = {}

        frozen: render.FrozenBoard = self.frozen_board
        view_masks: dict[int, Texture] = {}
        for i in range(self.num_cams):
            # One perception frame's image, and its player's mask, foreground and crop, cut at their box of it
            cam_image =     self.L[ChainLayers.perception_image][i] = render.PerceptionImageLayer()
            cam_mask =      self.L[ChainLayers.cam_mask][i] =       BoxImageLayer(GL_CLAMP_TO_BORDER)
            self.L[ChainLayers.cam_foreground][i] =                 BoxImageLayer(GL_CLAMP_TO_BORDER, (0.0, 0.0, 0.0, 0.0))
            self.L[ChainLayers.cam_crop][i] =                       BoxImageLayer()

            # The view: the camera image and the mask, centered on the player's pose
            view =          self.L[ChainLayers.view][i] =           ViewLayer(i, frozen, cam_image.texture, flow.view)
            view_masks[i] = view.output.mask

            # The color: the player's foreground colorized and the density's track color
            color =         self.L[ChainLayers.color][i] =          TrackColorLayer(i, view.window, flow.color, settings.colors)

            # The show's layers on the view
            self.L[ChainLayers.view_pose][i] =                      render.ViewPoseLayer(i, view.window,                               settings.view_pose, settings.colors)

            intro_geometry = self._intro_geometries[i] =            ViewWindow(i, cast(HasFrames, self._intro_proxy), cam_image.texture, flow.view.window)
            self.L[ChainLayers.intro_pose][i] =                     render.ViewPoseLayer(i, intro_geometry,                            settings.intro_sequence.pose, cast(render.ColorSettings, self._intro_color_proxy))

            silhouette =    self.L[ChainLayers.silhouette][i] =     render.SimilaritySilhouetteLayer(i, frozen, color.output.foreground, view_masks, settings.silhouette, settings.colors, self.max_players)

            # The flow's stages after the view
            self.L[ChainLayers.motion][i] =                         render.Motion2DLayer(flow.motion, DOMAIN)
            self.L[ChainLayers.bridge][i] =                         render.Bridge2DLayer(flow.bridge, DOMAIN)
            fluid =         self.L[ChainLayers.fluid][i] =          MotionFadeFluid2DLayer(flow.fluid, DOMAIN)

            # The show, which the show's states compose
            self.L[ChainLayers.composite][i] =                      render.LayerCompositor([fluid, silhouette], flow.lut)

            cam_layers = {layer: cam_dict[i] for layer, cam_dict in self.L.items() if i in cam_dict}
            for state, cls in STATES.items():
                self._states[state].append(cls(i, board, settings, cam_layers, partial(self._set_similarity_scale, i)))

        # What the viewports show: the monitors, beside the chain's layers
        self.viewports: render.Viewports[Monitor] = render.Viewports(settings.viewports, self._make_monitors(sources, gates))

        # The operator's window: a row of the cameras for each viewport in use
        self._window_size: tuple[int, int]                  # window 0's, from allocate on
        self._panel_aspect_ratios: list[float] = self._read_panel_aspect_ratios()
        self._layout_panels: list[int] = list(self.viewports.panels)     # the viewports the layout has rows for
        self.subdivision: render.Subdivision                # made in allocate, at window 0's size

        # The view's size, from allocate on
        self._view_size: tuple[int, int] = (0, 0)

        # The length of each tick, the flow's dt, held to twice the mean tick (`hold_tick`)
        self._tick_mean: float | None = None
        self._dt: float = 1.0 / 60.0

        # A reset asked for from another thread, applied at the next update on the GL thread
        self._reset_flow: Event = Event()
        self._flow_timestamps: dict[int, float] = {}        # each camera's capture the flow measured last

        # The border around each panel in the operator's window
        self._border: shaders.StrokeRect = shaders.StrokeRect()

        self._prev_state: ShowState | None = None
        self._active_states: list[StateLayer] = []

    def _make_monitors(self, sources: Sequence[HasCameraStatus], gates: Callable[[], PlayerGates]) -> dict[Monitor, render.Monitor]:
        """What the viewports can show, by its name, in the chain's order: the perception's monitors and the cameras'
        readings, each stage's two, the show, the timings, and the pose's with the motion time."""
        looks: MonitorsSettings = self.settings.monitors
        cams: range = range(self.num_cams)

        def image(i: int) -> render.PerceptionImageLayer:
            return cast(render.PerceptionImageLayer, self.L[ChainLayers.perception_image][i])

        monitors: dict[Monitor, render.Monitor] = {}
        for name, look in ((Monitor.PERCEPTION_0, looks.perception_0), (Monitor.PERCEPTION_1, looks.perception_1)):
            monitors[name] = render.Monitor(place=ChainLayers.perception_monitor, layers={
                i: render.PerceptionMonitorLayer(i, self.frozen_board, image(i), look, gates) for i in cams})
        monitors[Monitor.CAMERA_READINGS] = render.Monitor(place=ChainLayers.camera_readings, layers={
            i: render.CameraReadingsDraw(sources[i]) for i in cams})
        for place, stage, pair in ((ChainLayers.view_monitor, render.FlowStage.VIEW, ((Monitor.VIEW_0, looks.view_0), (Monitor.VIEW_1, looks.view_1))),
                                   (ChainLayers.color_monitor, render.FlowStage.COLOR, ((Monitor.COLOR_0, looks.color_0), (Monitor.COLOR_1, looks.color_1))),
                                   (ChainLayers.motion_monitor, render.FlowStage.MOTION, ((Monitor.MOTION_0, looks.motion_0), (Monitor.MOTION_1, looks.motion_1))),
                                   (ChainLayers.bridge_monitor, render.FlowStage.BRIDGE, ((Monitor.BRIDGE_0, looks.bridge_0), (Monitor.BRIDGE_1, looks.bridge_1))),
                                   (ChainLayers.fluid_monitor, render.FlowStage.FLUID, ((Monitor.FLUID_0, looks.fluid_0), (Monitor.FLUID_1, looks.fluid_1)))):
            for name, flat in pair:
                monitors[name] = render.Monitor(place=place, layers={i: render.Monitor2DLayer(stage, flat) for i in cams})
        for name, place in ((Monitor.VIEW_POSE, ChainLayers.view_pose), (Monitor.SILHOUETTE, ChainLayers.silhouette), (Monitor.SHOW, ChainLayers.composite)):
            monitors[name] = render.Monitor(place=place, layers=self.L[place])
        monitors[Monitor.TIME_SERIES] = render.Monitor(place=ChainLayers.time_series, layers={0: render.TimeSeriesLayer(self.frozen_board, looks.time_series)})     # the board's series, one for all cameras
        for name, pose in ((Monitor.POSE_0, looks.pose_0), (Monitor.POSE_1, looks.pose_1)):
            monitors[name] = render.Monitor(place=ChainLayers.pose_monitor, layers={
                i: render.PoseMonitorCompositor(i, self.frozen_board, pose, self.settings.colors) for i in cams})
        monitors[Monitor.MOTION_TIME] = render.Monitor(place=ChainLayers.motion_time, layers={
            i: render.MotionTimeDraw(i, self.frozen_board, looks.motion_time) for i in cams})
        return monitors

    def _monitor_layers(self) -> list[tuple[ChainLayers, render.LayerBase]]:
        """The monitors' own layers with their places; the show's and its layers' on the view are the chain's."""
        return [(ChainLayers(monitor.place), layer) for monitor in self.viewports.monitors.values() if monitor.place not in CHAIN_MONITORS
                for layer in monitor.layers.values()]

    # ========== The operator's window ==========

    def _make_layout(self) -> render.Subdivision:
        """A row for each viewport in use, a camera a column, each cell at the viewport's shape."""
        self._layout_panels = list(self.viewports.panels)
        rows: list[render.SubdivisionRow] = [
            render.SubdivisionRow(name=self._row_name(viewport), columns=self.num_cams, rows=1, src_aspect_ratio=aspect_ratio,
                                  padding=Point2f(1.0, 1.0))
            for viewport, aspect_ratio in zip(self.viewports.panels, self._panel_aspect_ratios)]
        return render.make_subdivision(rows, *self._window_size, True)

    @staticmethod
    def _row_name(viewport: int) -> str:
        return f"viewport_{viewport}"

    def _read_panel_aspect_ratios(self) -> list[float]:
        """The shape of each viewport's panel, the shape of its lowest monitor; the output's where there is none."""
        aspect_ratios: list[float] = []
        for viewport in self.viewports.panels:
            stack: list[render.Monitor] = self.viewports.stacks[viewport]
            width, height = self._monitor_size(stack[0]) if stack else (OUTPUT_WIDTH, OUTPUT_HEIGHT)
            aspect_ratios.append(width / height)
        return aspect_ratios

    def _update_layout(self) -> None:
        """Rebuild the layout when a viewport came or went or a panel's shape has changed."""
        aspect_ratios: list[float] = self._read_panel_aspect_ratios()
        if aspect_ratios != self._panel_aspect_ratios or self._layout_panels != self.viewports.panels:
            self._panel_aspect_ratios = aspect_ratios
            self.subdivision = self._make_layout()
            self.allocate_window_renders()

    def on_window_resize(self, window: int, width: int, height: int) -> None:
        if window != 0:
            return
        self._window_size = (width, height)
        self.subdivision = self._make_layout()
        self.allocate_window_renders()

    # ========== Allocation ==========

    def allocate(self) -> None:
        self._window_size = self.window_size(0)
        self._view_size = (self.flow.view.width, self.flow.view.height)
        self.subdivision = self._make_layout()
        chain_layers = [(layer_type, layer) for layer_type, cam_dict in self.L.items() for layer in cam_dict.values()]
        for layer_type, layer in chain_layers + self._monitor_layers():
            size: Size = size_of(layer_type)
            if size == Size.LARGE:
                layer.allocate(OUTPUT_WIDTH * 2, OUTPUT_HEIGHT * 2, GL_RGBA16F)
            elif size == Size.OUTPUT:
                layer.allocate(OUTPUT_WIDTH, OUTPUT_HEIGHT, GL_RGBA16F)
            elif size == Size.VIEW:
                layer.allocate(*self._view_size, GL_RGBA16F)
        self.allocate_window_renders()
        self._border.allocate()
        Shader.enable_hot_reload()

    def _follow_view_size(self) -> None:
        """Reallocate the view-sized layers when the view's size changed."""
        size: tuple[int, int] = (self.flow.view.width, self.flow.view.height)
        if size == self._view_size:
            return
        self._view_size = size
        chain_layers = [(layer_type, layer) for layer_type, cam_dict in self.L.items() for layer in cam_dict.values()]
        for layer_type, layer in chain_layers + self._monitor_layers():
            if size_of(layer_type) == Size.VIEW:
                layer.deallocate()
                layer.allocate(*size, GL_RGBA16F)

    def allocate_window_renders(self) -> None:
        """The panel-sized monitors at the largest cell of the operator's window."""
        sizes: list[tuple[int, int]] = [self.subdivision.get_allocation_size(self._row_name(viewport), 0) for viewport in self._layout_panels]
        w, h = max(sizes, default=(OUTPUT_WIDTH, OUTPUT_HEIGHT), key=lambda size: size[0] * size[1])
        for layer_type, layer in self._monitor_layers():
            if size_of(layer_type) == Size.PANEL:
                layer.deallocate()
                layer.allocate(max(w, 1), max(h, 1), GL_RGBA)

    def deallocate(self) -> None:
        for cam_dict in self.L.values():
            for layer in cam_dict.values():
                layer.deallocate()
        for _, layer in self._monitor_layers():
            layer.deallocate()
        self._border.deallocate()
        self._intro_player.close()

    def reset_flow(self) -> None:
        """Clear the view, the color, the motion, the bridge and the fluid at the next update; any thread."""
        self._reset_flow.set()

    # ========== The perception's frames ==========

    def _take_perception_frames(self) -> None:
        """Each camera's perception frames since the last tick, oldest first, into its layers: the image of the newest,
        and its player's mask, foreground and crop, the last kept where a frame's result did not run or the player's
        image was dropped, cleared where the frame has no player. While frozen the board gives none."""
        for i in range(self.num_cams):
            image = cast(render.PerceptionImageLayer, self.L[ChainLayers.perception_image][i])
            mask = cast(BoxImageLayer, self.L[ChainLayers.cam_mask][i])
            foreground = cast(BoxImageLayer, self.L[ChainLayers.cam_foreground][i])
            crop = cast(BoxImageLayer, self.L[ChainLayers.cam_crop][i])
            for frame in self.frozen_board.take_perception_frames(i):
                image.set_perception_frame(frame)
                self._take_masks(frame, mask, foreground)
                crops = frame[Crops].crops
                if crops is not None:
                    found = next(iter(crops.values()), None)
                    if found is None:
                        crop.set_image(None, None, None)
                    elif found.crop is not None:
                        crop.set_image(found.crop, found.box, frame.timestamp)

    @staticmethod
    def _take_masks(frame: PerceptionFrame, mask: BoxImageLayer, foreground: BoxImageLayer) -> None:
        """A frame's mask and foreground of its player into their layers, as `_take_perception_frames` says."""
        masks = frame[Masks].masks
        if masks is None:
            return
        found = next(iter(masks.values()), None)
        if found is None:
            mask.set_image(None, None, None)
            foreground.set_image(None, None, None)
        elif found.mask is not None:
            mask.set_image(found.mask, found.box, frame.timestamp)
            foreground.set_image(found.foreground, found.box, frame.timestamp)

    # ========== The flow ==========

    def _set_view_inputs(self) -> None:
        """Each camera's view input: the camera image and its player's mask, as the perception's layers hold them."""
        for i, _view in self.L[ChainLayers.view].items():
            image = cast(render.PerceptionImageLayer, self.L[ChainLayers.perception_image][i])
            mask = cast(BoxImageLayer, self.L[ChainLayers.cam_mask][i])
            cast(ViewLayer, _view).set_input(ViewInput(image.texture, image.timestamp, mask.texture, mask.box, mask.timestamp))

    def _set_color_inputs(self) -> None:
        """Each camera's color input: its player's foreground, as the perception's layer holds it, and the view's mask."""
        for i, _color in self.L[ChainLayers.color].items():
            foreground = cast(BoxImageLayer, self.L[ChainLayers.cam_foreground][i])
            view = cast(ViewLayer, self.L[ChainLayers.view][i])
            cast(TrackColorLayer, _color).set_input(TrackColorInput(foreground.texture, foreground.box, foreground.timestamp,
                                                                       view.output.mask, view.made))

    def _run_flow(self) -> None:
        """Each camera's motion on its view's image, gated by its view's mask, and its bridge over the time since the
        capture before, its density in the color stage's color; run when the view holds a new capture."""
        for i in range(self.num_cams):
            view = cast(ViewLayer, self.L[ChainLayers.view][i])
            timestamp: float | None = view.timestamp
            last: float | None = self._flow_timestamps.get(i)
            if timestamp is None or timestamp == last:
                continue
            interval: float = render.camera_frame_interval(timestamp, last, self.flow.motion.fps, self._dt, self._dt)
            self._flow_timestamps[i] = timestamp
            motion = cast(render.Motion2DLayer, self.L[ChainLayers.motion][i])
            bridge = cast(render.Bridge2DLayer, self.L[ChainLayers.bridge][i])
            color = cast(TrackColorLayer, self.L[ChainLayers.color][i])
            motion.set_input(render.MotionInput(view.output.image, timestamp, interval, mask=view.output.mask))
            motion.update()
            bridge.set_input(render.BridgeInput(motion.output.velocity, interval, color.output.color, mask=view.output.mask))
            bridge.update()

    def _set_similarity_scale(self, cam_id: int, value: float) -> None:
        """The show's cross-camera response for `cam_id`'s screen: its fluid's injections and its silhouette."""
        self._similarity_scales[cam_id] = value
        cast(render.SimilaritySilhouetteLayer, self.L[ChainLayers.silhouette][cam_id]).set_similarity_scale(value)

    def _run_fluids(self) -> None:
        """Each screen's fluid, a step a tick: one injection per camera's bridge, the own camera's at the player's
        motion, another's at the cross-camera similarity times the show's response; the density fades faster the more
        the own player moves."""
        bridges: dict[int, render.Bridge2DLayer] = {i: cast(render.Bridge2DLayer, layer) for i, layer in self.L[ChainLayers.bridge].items()}
        for i, _fluid in self.L[ChainLayers.fluid].items():
            fluid = cast(MotionFadeFluid2DLayer, _fluid)
            pose: Frame | None = self.frozen_board.get_frame(self.settings.stage, i)
            motion_value: float = float(pose[AngleMotion].value) if pose is not None and AngleMotion in pose else 0.0
            similarities: np.ndarray = (np.nan_to_num(pose[Similarity].values) if pose is not None and Similarity in pose
                                        else np.zeros(self.max_players)) * self._similarity_scales[i]
            fluid.set_fade_time(FADE_TIME_STILL - motion_value ** 2 * FADE_TIME_RANGE)
            injections: list[render.Injection] = []
            for j, bridge in bridges.items():
                output: render.BridgeOutput = bridge.output
                weight: float = motion_value if j == i else (float(similarities[j]) if j < len(similarities) else 0.0)
                injections.append(render.Injection(output.velocity, output.density, output.color, output.temperature,
                                                   output.acceleration, weight=weight, expansion=output.expansion))
            fluid.set_input(render.FluidInput(self._dt, injections))
            fluid.update()

    # ========== The tick ==========

    def update(self) -> None:
        if self.frame_interval > 0.0:
            self._dt, self._tick_mean = hold_tick(self.frame_interval, self._tick_mean)
        if self._reset_flow.is_set():
            self._reset_flow.clear()
            for layer_type in (ChainLayers.view, ChainLayers.color, ChainLayers.motion, ChainLayers.bridge, ChainLayers.fluid):
                for layer in self.L[layer_type].values():
                    cast(render.StageLayer, layer).reset()
            self._flow_timestamps.clear()

        self.frozen_board.set_frozen(self.settings.freeze_frame)
        self.viewports.update()
        self._update_layout()
        self._follow_view_size()

        # State transitions — enter/exit before layer updates so settings writes take effect
        sequencer_state = self.board.get_sequencer_state()
        state = ShowState(sequencer_state.state)
        progress = sequencer_state.state_progress
        prev_state = self._prev_state
        if state != prev_state:
            for s in self._active_states:
                s.exit()
            self._active_states = self._states.get(state, [])
            for s in self._active_states:
                s.enter()
            self._prev_state = state

        self._take_perception_frames()

        # The chain's layers, in its order, the view first, then the flow on the view
        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
        for layer_type in TICK_LAYERS:
            if layer_type == ChainLayers.view:
                self._set_view_inputs()     # from the perception's layers, taken in this tick
            elif layer_type == ChainLayers.color:
                self._set_color_inputs()
            for layer in self.L[layer_type].values():
                layer.update()
        self._run_flow()
        self._run_fluids()

        # Intro sequence overlay — tick player while the white example is on screen
        if state in INTRO_STATES:
            if prev_state not in INTRO_STATES:  # first frame of intro sequence
                self._intro_player.start(self.frame_timestamp)
            frames = self._intro_player.update(self.frame_timestamp)
            self._intro_proxy.set_frames(frames)
            for i in range(self.num_cams):
                self._intro_geometries[i].update()
                self.L[ChainLayers.intro_pose][i].update()
        else:
            if self._intro_player.active:
                self._intro_player.stop()
            self._intro_proxy.clear()

        for _view in self.L[ChainLayers.view].values():
            mask_timestamp: float | None = cast(ViewLayer, _view).mask_timestamp
            if mask_timestamp is not None:
                self.set_drawn(mask_timestamp)

        # State composition — after layer updates so textures are fresh
        for s in self._active_states:
            s.update(progress)

        # The monitors shown, beside the chain
        self._wire_monitors()
        for monitor in self.viewports.shown:
            if monitor.place not in CHAIN_MONITORS:
                for layer in monitor.layers.values():
                    layer.update()

    def _wire_monitors(self) -> None:
        """The shown flow monitors' input, every stage's ports; each monitor shows its own stage's."""
        monitors: list[render.Monitor2DLayer] = [cast(render.Monitor2DLayer, layer) for monitor in self.viewports.shown
                                                 if monitor.place in MONITORS for layer in monitor.layers.values()]
        if not monitors:
            return
        for i in range(self.num_cams):
            ports: dict[render.FlowStage, dict[str, Port]] = {
                render.FlowStage.VIEW: cast(ViewLayer, self.L[ChainLayers.view][i]).ports,
                render.FlowStage.COLOR: cast(TrackColorLayer, self.L[ChainLayers.color][i]).ports,
                render.FlowStage.MOTION: cast(render.Motion2DLayer, self.L[ChainLayers.motion][i]).ports,
                render.FlowStage.BRIDGE: cast(render.Bridge2DLayer, self.L[ChainLayers.bridge][i]).ports,
                render.FlowStage.FLUID: cast(render.Fluid2DLayer, self.L[ChainLayers.fluid][i]).ports,
            }
            for monitor in self.viewports.shown:
                if monitor.place in MONITORS and i in monitor.layers:
                    cast(render.Monitor2DLayer, monitor.layers[i]).set_input(render.MonitorInput(ports))

    # ========== Drawing ==========

    def draw(self, window: int, width: int, height: int) -> None:
        """Window 0 the operator's viewports, windows 1-3 each camera's output."""
        if window == 0:
            self._draw_panels(width, height)
        else:
            self._draw_output(window - 1, width, height)

    def _draw_panels(self, width: int, height: int) -> None:
        """Each viewport in use as a row, each camera's in its column."""
        clear_color()

        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)

        for viewport in self.viewports.panels:
            for i in range(self.num_cams):
                rect: Rect = self.subdivision.get_rect(self._row_name(viewport), i)
                self._draw_fit(self.viewports.stacks[viewport], i, rect.x, height - rect.y - rect.height, rect.width, rect.height, True)

    def _draw_output(self, cam_id: int, width: int, height: int) -> None:
        """Camera `cam_id`'s output: the output viewport's monitors in order, each fit to `width` × `height`."""
        clear_color()

        if cam_id >= self.num_cams:
            return

        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.ADD)

        self._draw_fit(self.viewports.stacks[render.OUTPUT_VIEWPORT], cam_id, 0, 0, width, height)

        BlendState.pop()

    def _draw_fit(self, stack: list[render.Monitor], cam_id: int, x: float, y: float, width: float, height: float, border: bool = False) -> None:
        """Draw camera `cam_id`'s layer of each monitor of a viewport's stack into a GL rect (origin bottom left) at its
        own shape, centered; with `border`, a border around each. A monitor of one layer for all cameras draws in the
        first column."""
        if width <= 0 or height <= 0:
            return
        for monitor in stack:
            layer: render.LayerBase | None = monitor.layers.get(cam_id)
            if layer is None:
                continue
            fit_x, fit_y, fit_width, fit_height = fit(*self._monitor_size(monitor), width, height)
            glViewport(int(x + fit_x), int(y + fit_y), int(fit_width), int(fit_height))
            layer.draw()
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
