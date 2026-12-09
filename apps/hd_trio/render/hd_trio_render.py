"""HD Trio render — the chain for the 3-camera fluid installation: the 2D flow from the view on, the final picture and its monitors."""

import math
from collections.abc import Callable, Sequence
from enum import Enum
from functools import partial
from threading import Event
from typing import cast

import numpy as np
from OpenGL.GL import GL_RGBA16F, GL_RGBA, glViewport

from modules.gl import Shader, BlendState, clear_color, Texture, shaders
from modules.window import Render
from modules.camera import HasCameraStatus
from modules.flow import Domain, Port, TextureKind, hold_tick
from modules.perception import Masks, PerceptionFrame, PlayerGates, segmentation
from modules.pose import Frame, Similarity, AngleMotion, MotionTime, SCALAR_FEATURES
from modules import render
from modules.settings import BaseSettings
from modules.utils import Rect, Point2f, Color, fit

from ..board import RenderBoard
from ..settings import FlowSettings, Monitor, RenderSettings, HdTrioState, Stage, ViewportsSettings, HdTrioPoseMonitorLineSettings, \
    HdTrioWindowManagerSettings
from ..intro import INTRO_STATES, Intro
from .render_states import STATES, RenderState
from .layers import ViewWindow, ViewInput, ViewLayer, PlayerColorInput, PlayerColorLayer, FigureLayer, SimilarityInput, SimilarityLayer, MotionFadeFluid2DInput, MotionFadeFluid2DLayer
from .chain import ChainLayers, ChainStage, Size, CHAIN, CHAIN_MONITORS, MONITORS, TICK_LAYERS, size_of, shape_of


OUTPUT_WIDTH: int = 1080
OUTPUT_HEIGHT: int = 1920
DOMAIN: Domain = Domain(OUTPUT_WIDTH / OUTPUT_HEIGHT)   # the area the flow simulates, the centered view's; every stage is a grid on it

FADE_TIME_STEP: float = 0.1     # s: the change in a screen's fade that its display shows
# The flow stages' flat monitors: each kind's place in the chain and the stage it shows
FLAT_MONITORS: dict[Monitor, tuple[ChainLayers, ChainStage]] = {
    Monitor.VIEW:   (ChainLayers.view_monitor, ChainStage.VIEW),
    Monitor.COLOR:  (ChainLayers.color_monitor, ChainStage.COLOR),
    Monitor.FIGURE: (ChainLayers.figure_monitor, ChainStage.FIGURE),
    Monitor.SIMILARITY: (ChainLayers.similarity_monitor, ChainStage.SIMILARITY),
    Monitor.MOTION: (ChainLayers.motion_monitor, ChainStage.MOTION),
    Monitor.BRIDGE: (ChainLayers.bridge_monitor, ChainStage.BRIDGE),
    Monitor.FLUID:  (ChainLayers.fluid_monitor, ChainStage.FLUID),
}
# The monitors that show a layer of the chain: each kind's place
CHAIN_PLACES: dict[Monitor, ChainLayers] = {
    Monitor.CAMERA_READINGS: ChainLayers.camera_readings,
    Monitor.FINAL:           ChainLayers.composite,
}

BORDER: Color = Color(0.4, 0.4, 0.4)    # the border around each panel in the operator's window, so a black layer shows
BORDER_WIDTH: float = 2.0       # px


class HdTrioRender(Render):
    def __init__(self, board: RenderBoard, settings: RenderSettings, viewports: ViewportsSettings, flow: FlowSettings, intro: Intro,
                 window: HdTrioWindowManagerSettings, num_cams: int, max_players: int, sources: Sequence[HasCameraStatus],
                 gates: Callable[[], PlayerGates], pose_at: Callable[[int, float], Frame | None]) -> None:
        """`viewports` are the viewports' and the monitors' settings; `flow` is the flow chain's settings; `num_cams` and `max_players` the app's counts; `intro` the intro figure, whose frames its window reads; `sources` the cameras, whose readings a monitor shows; `gates` the
        player selector's, whose areas the perception monitor shows; `pose_at` a player's pose at a capture's time,
        LERP's crossing read there, which places each perception frame's view."""
        super().__init__(window)
        self.window: HdTrioWindowManagerSettings = window
        self.max_players: int = max_players
        self.num_cams: int = num_cams
        self.settings: RenderSettings = settings
        self.flow: FlowSettings = flow

        self.board: RenderBoard = board
        self._pose_at: Callable[[int, float], Frame | None] = pose_at
        self.frozen_board: render.FrozenBoard = render.FrozenBoard(board, Stage, SCALAR_FEATURES, self.num_cams)     # what the layers read the board through

        self.L: dict[ChainLayers, dict[int, render.LayerBase]] = {layer: {} for layer in ChainLayers}
        self._states: dict[HdTrioState, list[RenderState]] = {state: [] for state in STATES}
        self._similarity_scales: dict[int, float] = {i: 1.0 for i in range(self.num_cams)}    # each camera's similarity scale, the sequencer's

        masks: dict[int, Texture] = {}       # every camera's mask in its player's color, the color stages'
        images: dict[int, render.PerceptionImageLayer] = {i: render.PerceptionImageLayer() for i in range(self.num_cams)}
        # The intro figure's window, worked out once on its camera's image; its figure is drawn on every screen
        self._intro: Intro = intro
        self._intro_window: ViewWindow = ViewWindow(images[intro.settings.cam_id].texture, flow.view.window)
        for i in range(self.num_cams):
            # One perception frame's image
            cam_image =     self.L[ChainLayers.perception_image][i] = images[i]

            # The camera's readings over its image, a panel's size
            self.L[ChainLayers.camera_readings][i] =                render.CameraReadingsDraw(sources[i])

            # The view: the camera image and the mask, centered on the player's pose
            view =          self.L[ChainLayers.view][i] =           ViewLayer(cam_image.texture, flow.view)

            # The color: the player's color, and the view's mask and image in it
            color =         self.L[ChainLayers.color][i] =          PlayerColorLayer(i, flow.color)
            masks[i] = color.output.mask

            # The figure: the player's pose on the view, in the player's color, and the intro figure's in its own
            self.L[ChainLayers.figure][i] =                         FigureLayer(view.window, flow.figure, partial(self._player_color, i))
            self.L[ChainLayers.intro_figure][i] =                   FigureLayer(self._intro_window, intro.settings.pose, lambda: intro.settings.color)

            # The similarity: every camera's mask by how alike the players move, the own one mixed with its foreground
            similarity =    self.L[ChainLayers.similarity][i] =     SimilarityLayer(i, color.output.foreground, masks, flow.similarity)

            # The flow's stages after the view
            self.L[ChainLayers.motion][i] =                         render.Motion2DLayer(flow.motion, DOMAIN)
            self.L[ChainLayers.bridge][i] =                         render.Bridge2DLayer(flow.bridge, DOMAIN)
            fluid =         self.L[ChainLayers.fluid][i] =          MotionFadeFluid2DLayer(flow.fluid, DOMAIN)

            # The final picture, which the sequencer's states compose
            self.L[ChainLayers.composite][i] =                      render.LayerCompositor([fluid, similarity], flow.lut)

            cam_layers = {layer: cam_dict[i] for layer, cam_dict in self.L.items() if i in cam_dict}
            for state, cls in STATES.items():
                self._states[state].append(cls(i, cam_layers, partial(self._set_similarity_scale, i)))

        # What the viewports show: the monitors placed in them, beside the chain's layers
        self._gates: Callable[[], PlayerGates] = gates
        self.viewports: render.Viewports = render.Viewports(viewports, self._make_monitor)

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

        # Each camera's player's mask, RVM's, the last a frame brought
        self._masks: dict[int, segmentation.Image | None] = {}
        self._flow_timestamps: dict[int, float] = {}        # each camera's capture the flow measured last

        # The border around each panel in the operator's window
        self._border: shaders.StrokeRect = shaders.StrokeRect()

        self._prev_state: HdTrioState | None = None
        self._active_states: list[RenderState] = []

    def _make_monitor(self, kind: Enum, settings: BaseSettings) -> render.Monitor:
        """A monitor of `kind` on `settings`, a layer per camera; the cameras' readings, the final picture and its
        layers on the view are the chain's layers."""
        cams: range = range(self.num_cams)
        match Monitor(kind):
            case Monitor.PERCEPTION:
                return render.Monitor(place=ChainLayers.perception_monitor, layers={
                    i: render.PerceptionMonitorLayer(i, self.frozen_board, cast(render.PerceptionImageLayer, self.L[ChainLayers.perception_image][i]),
                                                     cast(render.PerceptionMonitorSettings, settings), self._gates) for i in cams})
            case Monitor.CAMERA_READINGS | Monitor.FINAL as chain:
                place: ChainLayers = CHAIN_PLACES[chain]
                return render.Monitor(place=place, layers=self.L[place], owned=False)
            case Monitor.TIME_SERIES:     # the board's series, one for all cameras
                return render.Monitor(place=ChainLayers.time_series, layers={
                    0: render.TimeSeriesLayer(self.frozen_board, cast(render.TimeSeriesLayerSettings, settings))})
            case Monitor.POSE:
                return render.Monitor(place=ChainLayers.pose_monitor, layers={
                    i: render.PoseMonitorCompositor(i, self.frozen_board, cast(render.PoseMonitorSettings, settings),
                                                    partial(self._pose_monitor_line_color, i, cast(HdTrioPoseMonitorLineSettings, cast(render.PoseMonitorSettings, settings).lines)),
                                                    self._player_colors) for i in cams})
            case Monitor.MOTION_TIME:
                return render.Monitor(place=ChainLayers.motion_time, layers={
                    i: render.MotionTimeDraw(i, self.frozen_board, cast(render.MotionTimeDrawSettings, settings)) for i in cams})
            case flat:
                place, stage = FLAT_MONITORS[flat]
                return render.Monitor(place=place, layers={
                    i: render.Monitor2DLayer(stage, cast(render.Monitor2DLayerSettings, settings)) for i in cams})

    def _monitor_layers(self) -> list[tuple[ChainLayers, render.LayerBase]]:
        """The monitors' own layers with their places; the readings', the final picture's and its layers' on the view
        are the chain's."""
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
                    self._allocate_layer(ChainLayers(monitor.place), layer)
                    if size_of(ChainLayers(monitor.place)) == Size.PANEL:
                        layer.allocate(*self._panel_size(), GL_RGBA)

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
        for layer_type, layer in self._chain_layers() + self._monitor_layers():
            self._allocate_layer(layer_type, layer)
        self.allocate_window_renders()
        self._border.allocate()
        Shader.enable_hot_reload()

    def _chain_layers(self) -> list[tuple[ChainLayers, render.LayerBase]]:
        """The chain's layers with their places."""
        return [(layer_type, layer) for layer_type, cam_dict in self.L.items() for layer in cam_dict.values()]

    def _allocate_layer(self, layer_type: ChainLayers, layer: render.LayerBase) -> None:
        """A layer at its size in the chain; a panel-sized one waits for the panels' size (`allocate_window_renders`)."""
        size: Size = size_of(layer_type)
        if size == Size.LARGE:
            layer.allocate(OUTPUT_WIDTH * 2, OUTPUT_HEIGHT * 2, GL_RGBA16F)
        elif size == Size.OUTPUT:
            layer.allocate(OUTPUT_WIDTH, OUTPUT_HEIGHT, GL_RGBA16F)
        elif size == Size.VIEW:
            layer.allocate(*self._view_size, GL_RGBA16F)

    def _follow_view_size(self) -> None:
        """Reallocate the view-sized layers when the view's size changed."""
        size: tuple[int, int] = (self.flow.view.width, self.flow.view.height)
        if size == self._view_size:
            return
        self._view_size = size
        for layer_type, layer in self._chain_layers() + self._monitor_layers():
            if size_of(layer_type) == Size.VIEW:
                layer.deallocate()
                layer.allocate(*size, GL_RGBA16F)

    def _panel_size(self) -> tuple[int, int]:
        """The largest cell of the operator's window."""
        sizes: list[tuple[int, int]] = [self.subdivision.get_allocation_size(self._row_name(viewport), 0) for viewport in self._layout_panels]
        w, h = max(sizes, default=(OUTPUT_WIDTH, OUTPUT_HEIGHT), key=lambda size: size[0] * size[1])
        return max(w, 1), max(h, 1)

    def allocate_window_renders(self) -> None:
        """The panel-sized layers, the chain's and the monitors', at the largest cell of the operator's window."""
        size: tuple[int, int] = self._panel_size()
        for layer_type, layer in self._chain_layers() + self._monitor_layers():
            if size_of(layer_type) == Size.PANEL:
                layer.deallocate()
                layer.allocate(*size, GL_RGBA)

    def deallocate(self) -> None:
        for cam_dict in self.L.values():
            for layer in cam_dict.values():
                layer.deallocate()
        for _, layer in self._monitor_layers():
            layer.deallocate()
        self._border.deallocate()

    def reset_flow(self) -> None:
        """Clear the view, the color, the motion, the bridge and the fluid at the next update; any thread."""
        self._reset_flow.set()

    # ========== The perception's frames ==========

    def _run_perception_frames(self) -> None:
        """Every perception frame since the last tick, each camera's oldest first, through the frame's layers
        (`_run_perception_frame`). A tick without a frame runs none of them, so no stage works on a frame twice. With
        `freeze_frame` the frozen board gives none and only the view and the color run, on the last frame."""
        for i in range(self.num_cams):
            frames: list[PerceptionFrame] = self.frozen_board.take_perception_frames(i)
            if self.settings.freeze_frame:
                self.L[ChainLayers.view][i].update()
                self._run_color(i)
                continue
            for index, frame in enumerate(frames):
                self._run_perception_frame(i, frame, same_tick=index > 0)

    def _run_perception_frame(self, i: int, frame: PerceptionFrame, same_tick: bool) -> None:
        """One frame of camera `i`: its image into GL; the view of it with its player's mask (RVM's, the last kept
        where the frame's segmentation did not run or the player's mask was dropped, none where the frame has no
        player), its window from the player's pose at the frame's capture time; the color from the view; and, when the
        view holds the frame, the motion on the view's image, gated by its mask, and the bridge over the time since the
        capture before, its density in the color stage's color. `same_tick`: another frame in this tick, whose bridge
        outputs the fluid takes with the last's."""
        image = cast(render.PerceptionImageLayer, self.L[ChainLayers.perception_image][i])
        view = cast(ViewLayer, self.L[ChainLayers.view][i])

        image.set_perception_frame(frame)
        image.update()
        masks: segmentation.ImageDict | None = frame[Masks].masks
        if masks is not None:                           # None: the segmenter did not run on it, the last one stays
            found: segmentation.Image | None = masks[min(masks)] if masks else None
            if found is None or found.mask is not None:     # a mask None (a batch the segmenter dropped) keeps the last one
                self._masks[i] = found
        view.set_input(ViewInput(image.texture, frame.timestamp, self._masks.get(i), self._pose_at(i, frame.timestamp)))
        view.update()
        color: PlayerColorLayer = self._run_color(i)

        if view.timestamp != frame.timestamp:           # no view of it: no player placed it
            return
        last: float | None = self._flow_timestamps.get(i)
        interval: float = render.camera_frame_interval(frame.timestamp, last, self.flow.motion.fps, self._dt, self._dt)
        self._flow_timestamps[i] = frame.timestamp
        motion = cast(render.Motion2DLayer, self.L[ChainLayers.motion][i])
        bridge = cast(render.Bridge2DLayer, self.L[ChainLayers.bridge][i])
        motion.set_input(render.MotionInput(view.output.image, frame.timestamp, interval, mask=view.output.mask))
        motion.update()
        bridge.set_input(render.BridgeInput(motion.output.velocity, interval, color.output.color, mask=view.output.mask,
                                            same_tick=same_tick))
        bridge.update()

    def _run_color(self, i: int) -> PlayerColorLayer:
        """Camera `i`'s color from its view's image and mask, and what the view was made from."""
        view = cast(ViewLayer, self.L[ChainLayers.view][i])
        color = cast(PlayerColorLayer, self.L[ChainLayers.color][i])
        color.set_input(PlayerColorInput(view.output.image, view.output.mask, view.made))
        color.update()
        return color

    def _player_color(self, cam_id: int) -> Color:
        """`cam_id`'s player's color, the flow's color card's."""
        colors: list[Color] = self.flow.color.players.player_colors
        return colors[cam_id % len(colors)]

    def _player_colors(self) -> list[Color]:
        """The players' colors, one per camera, the flow's color card's."""
        return self.flow.color.players.player_colors

    def _pose_monitor_line_color(self, cam_id: int, lines: HdTrioPoseMonitorLineSettings) -> Color:
        """The pose monitor's lines' color on camera `cam_id`: its player's with `player_color`, else their own."""
        return self._player_color(cam_id) if lines.player_color else lines.color

    # ========== The pose at the render's stage ==========

    @staticmethod
    def _motion_time(pose: Frame | None) -> float:
        """The player's `MotionTime`; 0 without a player."""
        value: float = pose[MotionTime].value if pose is not None else float('nan')
        return 0.0 if math.isnan(value) else value

    @staticmethod
    def _motion(pose: Frame | None) -> float:
        """The player's `AngleMotion`, 0 to 1; 0 without a player."""
        return float(pose[AngleMotion].value) if pose is not None and AngleMotion in pose else 0.0

    def _similarities(self, pose: Frame | None) -> np.ndarray:
        """The players' similarities to the player, one per player; 0 where there is none."""
        return (np.nan_to_num(pose[Similarity].values) if pose is not None and Similarity in pose
                else np.zeros(self.max_players))

    def _set_similarity_scale(self, cam_id: int, value: float) -> None:
        """The sequencer's similarity scale for `cam_id`'s screen: its fluid's injections and its similarity."""
        self._similarity_scales[cam_id] = value

    def _run_similarities(self, poses: list[Frame | None]) -> None:
        """Each screen's similarity, a tick after every camera's color: its player's motion and similarities, the
        number of active players and the sequencer's similarity scale."""
        active_players: int = len(self.frozen_board.get_frames(self.settings.stage))
        for i, _similarity in self.L[ChainLayers.similarity].items():
            similarity = cast(SimilarityLayer, _similarity)
            similarity.set_input(SimilarityInput(self._motion(poses[i]), self._similarities(poses[i]), active_players,
                                                 self._similarity_scales[i]))
            similarity.update()

    def _run_fluids(self, poses: list[Frame | None]) -> None:
        """Each screen's fluid, a step a tick: one injection per camera's bridge, the own camera's at the player's
        motion, another's at the cross-camera similarity times the sequencer's similarity scale; the density fades
        faster the more the own player moves."""
        bridges: dict[int, render.Bridge2DLayer] = {i: cast(render.Bridge2DLayer, layer) for i, layer in self.L[ChainLayers.bridge].items()}
        for i, _fluid in self.L[ChainLayers.fluid].items():
            fluid = cast(MotionFadeFluid2DLayer, _fluid)
            motion_value: float = self._motion(poses[i])
            similarities: np.ndarray = self._similarities(poses[i]) * self._similarity_scales[i]
            injections: list[render.Injection] = []
            for j, bridge in bridges.items():
                output: render.BridgeOutput = bridge.output
                weight: float = motion_value if j == i else (float(similarities[j]) if j < len(similarities) else 0.0)
                injections.append(render.Injection(output.velocity, output.density, output.color, output.temperature,
                                                   output.acceleration, weight=weight, expansion=output.expansion))
            fluid.set_input(MotionFadeFluid2DInput(self._dt, injections, motion=motion_value))
            fluid.update()
        self._show_fade_times()

    def _show_fade_times(self) -> None:
        """Each screen's density fade on the fluid card (`fade_time_used`), written when one changes by
        `FADE_TIME_STEP` or more."""
        fade_times: list[float] = [round(cast(MotionFadeFluid2DLayer, fluid).fade_time, 1) for fluid in self.L[ChainLayers.fluid].values()]
        shown: list[float] = self.flow.fluid.fade_time_used
        if len(shown) != len(fade_times) or any(abs(a - b) >= FADE_TIME_STEP for a, b in zip(fade_times, shown)):
            self.flow.fluid.fade_time_used = fade_times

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
        self._follow_viewports()
        self._update_layout()
        self._follow_view_size()

        # State transitions — enter/exit before layer updates, so the similarity scale a state sets holds this tick
        sequencer_state = self.board.get_sequencer_state()
        state = HdTrioState(sequencer_state.state)
        progress = sequencer_state.state_progress
        poses: list[Frame | None] = [self.frozen_board.get_frame(self.settings.stage, i) for i in range(self.num_cams)]
        motion_times: list[float] = [self._motion_time(pose) for pose in poses]
        prev_state = self._prev_state
        if state != prev_state:
            for s in self._active_states:
                s.exit()
            self._active_states = self._states.get(state, [])
            for s in self._active_states:
                s.enter(motion_times[s.cam_id])
            self._prev_state = state

        # The chain: each perception frame through the view and the flow, the layers on the view, the similarities, the fluids
        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
        self._run_perception_frames()
        for layer_type in TICK_LAYERS:
            for layer in self.L[layer_type].values():
                layer.update()
        self._run_similarities(poses)
        self._run_fluids(poses)

        # The intro figure, while the intro states show it: its window once, from its LERP pose, its lines on every screen
        if state in INTRO_STATES:
            self._intro_window.update(self._intro.frames.get_frame(Stage.LERP, self._intro.settings.cam_id))
            for layer in self.L[ChainLayers.intro_figure].values():
                layer.update()

        for _view in self.L[ChainLayers.view].values():
            mask_timestamp: float | None = cast(ViewLayer, _view).mask_timestamp
            if mask_timestamp is not None:
                self.set_drawn(mask_timestamp)

        # State composition — after layer updates so textures are fresh
        for s in self._active_states:
            s.update(progress, motion_times[s.cam_id])

        # The monitors shown, beside the chain, each layer once
        self._wire_monitors()
        self._wire_pose_monitors()
        updated: set[int] = set()
        for monitor in self.viewports.shown:
            if monitor.place not in CHAIN_MONITORS:
                for layer in monitor.layers.values():
                    if id(layer) not in updated:
                        updated.add(id(layer))
                        layer.update()

    def _wire_monitors(self) -> None:
        """The shown flow monitors' input, every stage's ports; each monitor shows its own stage's."""
        monitors: list[render.Monitor2DLayer] = [cast(render.Monitor2DLayer, layer) for monitor in self.viewports.shown
                                                 if monitor.place in MONITORS for layer in monitor.layers.values()]
        if not monitors:
            return
        for i in range(self.num_cams):
            ports: dict[ChainStage, dict[str, Port]] = {
                ChainStage.VIEW: cast(ViewLayer, self.L[ChainLayers.view][i]).ports,
                ChainStage.COLOR: cast(PlayerColorLayer, self.L[ChainLayers.color][i]).ports,
                ChainStage.FIGURE: self._figure_ports(i),
                ChainStage.SIMILARITY: cast(SimilarityLayer, self.L[ChainLayers.similarity][i]).ports,
                ChainStage.MOTION: cast(render.Motion2DLayer, self.L[ChainLayers.motion][i]).ports,
                ChainStage.BRIDGE: cast(render.Bridge2DLayer, self.L[ChainLayers.bridge][i]).ports,
                ChainStage.FLUID: cast(render.Fluid2DLayer, self.L[ChainLayers.fluid][i]).ports,
            }
            for monitor in self.viewports.shown:
                if monitor.place in MONITORS and i in monitor.layers:
                    cast(render.Monitor2DLayer, monitor.layers[i]).set_input(render.MonitorInput(ports))

    def _figure_ports(self, i: int) -> dict[str, Port]:
        """The figure's ports on camera `i`'s screen: the player's lines and the intro figure's."""
        ports: dict[str, Port] = {'player': Port(self.L[ChainLayers.figure][i].texture, TextureKind.IMAGE),
                                  'intro': Port(self.L[ChainLayers.intro_figure][i].texture, TextureKind.IMAGE)}
        return {name: port for name, port in ports.items() if port.texture.allocated}

    def _wire_pose_monitors(self) -> None:
        """The shown pose monitors' window, the view's, which turns with the player."""
        for monitor in self.viewports.shown:
            if monitor.place != ChainLayers.pose_monitor:
                continue
            for i, layer in monitor.layers.items():
                cast(render.PoseMonitorCompositor, layer).set_window(cast(ViewLayer, self.L[ChainLayers.view][i]).window)

    # ========== Drawing ==========

    def draw(self, window: int, width: int, height: int) -> None:
        """Window 0 the operator's viewports, windows 1-3 each camera's output."""
        if window == 0:
            self._draw_panels(width, height)
        else:
            self._draw_output(window - 1, width, height)

    def _draw_panels(self, width: int, height: int) -> None:
        """Each viewport in use as a row, each camera's in its column."""
        background: Color = self.window.operator_background
        clear_color(background.r, background.g, background.b, 1.0)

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
