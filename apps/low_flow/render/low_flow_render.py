"""Low Flow render — split-view layer graph with the 2D flow: view, color, motion, bridge and fluid."""

from enum import Enum
from threading import Event
from typing import Callable, cast

import numpy as np
from OpenGL.GL import GL_RGBA16F

from modules.gl import GpuTimer, Shader, BlendState, Texture
from modules.window import Render
from modules.flow import Domain, Port, hold_tick
from modules.perception import FrameMasks, PerceptionFrame, Masks, PlayerGates, segmentation
from modules.pose import SCALAR_FEATURES
from modules import render
from modules.settings import BaseSettings

from ..board import RenderBoard
from ..settings import FlowSettings, Monitor, RenderSettings, Stage, LowFlowWindowManagerSettings
from .layers import ViewInput, ViewOutput, ViewLayer, FinalDraw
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
    Monitor.FLUID:  (ChainLayers.fluid_monitor, render.FlowStage.FLUID),
}


class LowFlowRender(Render):
    def __init__(self, board: RenderBoard, settings: RenderSettings, flow: FlowSettings, screen_recordings: str,
                 gates: Callable[[], PlayerGates], num_cams: int = 1, max_players: int = 1) -> None:
        """`flow` is the flow chain's settings; `screen_recordings` the folder the screen recordings go to; `gates` the
        player selector's, whose areas the perception monitor shows."""
        super().__init__(settings.window)
        self.window: LowFlowWindowManagerSettings = settings.window
        self.max_players: int = max_players
        self.num_cams: int = num_cams
        self.settings: RenderSettings = settings
        self.flow: FlowSettings = flow

        self.frozen_board: render.FrozenBoard = render.FrozenBoard(board, Stage, SCALAR_FEATURES, num_cams)     # what it reads the board through

        self.L: dict[ChainLayers, dict[int, render.LayerBase]] = {layer: {} for layer in ChainLayers}

        for i in range(self.num_cams):
            self.L[ChainLayers.perception_image][i] = render.PerceptionImageLayer()

            # The stages
            self.L[ChainLayers.view][i] =                        ViewLayer(           flow.view, DOMAIN)
            self.L[ChainLayers.color][i] =                       render.ColorLayer(   flow.color)
            self.L[ChainLayers.motion][i] =                      render.Motion2DLayer(flow.motion, DOMAIN)
            self.L[ChainLayers.bridge][i] =                      render.Bridge2DLayer(flow.bridge, DOMAIN)
            fluid = self.L[ChainLayers.fluid][i] =               render.Fluid2DLayer(flow.fluid, DOMAIN)
            self.L[ChainLayers.final][i] =                        FinalDraw(fluid, flow.lut)

        # What the viewports show: the monitors placed in them, beside the chain's layers
        self._gates: Callable[[], PlayerGates] = gates
        self.viewports: render.Viewports = render.Viewports(settings.viewports, self._make_monitor)
        self.viewports_draw: render.ViewportsDraw = render.ViewportsDraw(self.viewports, settings.window, self._monitor_size,
                                                                         self._layer_size, (OUTPUT_WIDTH, OUTPUT_HEIGHT))

        # The length of each tick, the flow's dt, held to twice the mean tick (`hold_tick`)
        self._tick_mean: float | None = None
        self._dt: float = 1.0 / 60.0

        # A reset asked for from another thread, applied at the next update on the GL thread
        self._reset_flow: Event = Event()

        self._view_timer: GpuTimer = GpuTimer("GPU view")
        self._view_size: tuple[int, int] = (0, 0)       # the view layers' size, set in allocate

        self._perception_frame_timestamps: dict[int, float] = {}     # each camera's frame run last
        self._masks: dict[int, segmentation.Image | None] = {}       # each camera's last mask, kept over a missing one
        self._frame_masks: dict[int, np.ndarray | None] = {}         # each camera's last of the camera's, so too

        # The fluid's input, built right before it runs, from what ran before it this tick
        self._wirings: dict[ChainLayers, Callable[[], None]] = {
            ChainLayers.fluid: self._wire_fluid,
        }

        # The screen recording: the output's viewport, or the main window
        self.screen_recording: render.ScreenRecordingCompositor = render.ScreenRecordingCompositor(settings.screen_recording, screen_recordings)

    def _make_monitor(self, kind: Enum, settings: BaseSettings) -> render.Monitor:
        """A monitor of `kind` on `settings`, a layer per camera; the final picture is the chain's final layer."""
        cams: range = range(self.num_cams)
        match Monitor(kind):
            case Monitor.PERCEPTION:
                return render.Monitor(place=ChainLayers.perception_monitor, layers={
                    i: render.PerceptionMonitorLayer(i, self.frozen_board, cast(render.PerceptionImageLayer, self.L[ChainLayers.perception_image][i]),
                                                     cast(render.PerceptionMonitorSettings, settings), self._gates) for i in cams})
            case Monitor.FINAL:
                return render.Monitor(place=ChainLayers.final, layers=self.L[ChainLayers.final], owned=False)
            case Monitor.TIME_SERIES:     # the board's series, one for all cameras
                return render.Monitor(place=ChainLayers.time_series, layers={
                    0: render.TimeSeriesLayer(self.frozen_board, cast(render.TimeSeriesLayerSettings, settings))})
            case Monitor.POSE:
                return render.Monitor(place=ChainLayers.pose_monitor, layers={
                    i: render.PoseMonitorCompositor(i, self.frozen_board, cast(render.PoseMonitorSettings, settings)) for i in cams})
            case flat:
                place, stage = FLAT_MONITORS[flat]
                return render.Monitor(place=place, layers={
                    i: render.Monitor2DLayer(stage, cast(render.Monitor2DLayerSettings, settings)) for i in cams})

    def on_window_resize(self, window: int, width: int, height: int) -> None:
        self.viewports_draw.resize(width, height)

    def allocate(self) -> None:
        self._view_size = (self.flow.view.width, self.flow.view.height)
        for layer_type, cam_dict in self.L.items():
            for layer in cam_dict.values():
                size: tuple[int, int, int] | None = self._layer_size(layer_type)
                assert size is not None, f'{layer_type.name}: a layer of the chain is not panel-sized'
                layer.allocate(*size)
        self.viewports_draw.allocate(self.window_size(0))
        self.screen_recording.allocate()
        Shader.enable_hot_reload()

    def _layer_size(self, place: int) -> tuple[int, int, int] | None:
        """A chain place's allocation, width, height and GL format; None for a panel-sized one."""
        size: Size = size_of(ChainLayers(place))
        if size == Size.LARGE:
            return OUTPUT_WIDTH * 2, OUTPUT_HEIGHT * 2, GL_RGBA16F
        if size == Size.VIEW:
            return *self._view_size, GL_RGBA16F
        if size == Size.OUTPUT:
            return OUTPUT_WIDTH, OUTPUT_HEIGHT, GL_RGBA16F
        return None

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
        self.viewports_draw.deallocate()
        self._view_timer.deallocate()

    def reset_flow(self) -> None:
        """Clear the motion, the bridge and the fluid at the next update; any thread."""
        self._reset_flow.set()

    def _flow_monitors(self, monitors: list[render.Monitor]) -> list[render.Monitor2DLayer]:
        """The layers of the flow stages' monitors among `monitors`."""
        return [cast(render.Monitor2DLayer, layer) for monitor in monitors if monitor.place in MONITORS
                for layer in monitor.layers.values()]

    def update(self) -> None:
        if self.frame_interval > 0.0:
            self._dt, self._tick_mean = hold_tick(self.frame_interval, self._tick_mean)
        if self._reset_flow.is_set():
            self._reset_flow.clear()
            for layer_type in [ChainLayers.motion, ChainLayers.bridge, ChainLayers.fluid]:
                for layer in self.L[layer_type].values():
                    cast(render.StageLayer, layer).reset()

        self.frozen_board.set_frozen(self.settings.freeze_frame)
        self.viewports_draw.update()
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
        """One frame: its image into GL, the view of it with its player's mask, the density's color from the view, the
        motion on the view's image, and the bridge stepping over the time since the frame before, the density's color
        the color stage's. `same_tick`: another frame in this tick, whose bridge outputs the fluid takes with the
        last's."""
        image = cast(render.PerceptionImageLayer, self.L[ChainLayers.perception_image][i])
        view = cast(ViewLayer, self.L[ChainLayers.view][i])

        image.set_perception_frame(frame)
        image.update()
        if FrameMasks in frame:
            frame_masks: FrameMasks = frame[FrameMasks]
            if frame_masks.image is not None:           # one without its mask (dropped) keeps the last
                self._frame_masks[i] = frame_masks.mask(min(frame_masks.slots)) if frame_masks.slots else None
            view.set_input(ViewInput(image.texture, frame.timestamp, frame_mask=self._frame_masks.get(i)))
        else:
            masks: segmentation.ImageDict | None = frame[Masks].masks
            if masks is not None:                           # None: the segmenter did not run on it, the last one stays
                found: segmentation.Image | None = masks[min(masks)] if masks else None
                if found is None or found.mask is not None:     # a mask None (a batch the segmenter dropped) keeps the last one
                    self._masks[i] = found
            view.set_input(ViewInput(image.texture, frame.timestamp, self._masks.get(i)))
        self._view_timer.begin()
        view.update()
        self._view_timer.end()
        color: render.ColorLayer = self._run_color(i, view)

        motion = cast(render.Motion2DLayer, self.L[ChainLayers.motion][i])
        bridge = cast(render.Bridge2DLayer, self.L[ChainLayers.bridge][i])
        interval: float = render.camera_frame_interval(frame.timestamp, self._perception_frame_timestamps.get(i), self.flow.motion.fps, self._dt, self._dt)
        self._perception_frame_timestamps[i] = frame.timestamp
        self.set_drawn(frame.timestamp)
        output: ViewOutput = view.output
        motion.set_input(render.MotionInput(output.image, frame.timestamp, interval, mask=output.mask))
        motion.update()
        bridge.set_input(render.BridgeInput(motion.output.velocity, interval, color.output.color, mask=output.mask,
                                            same_tick=same_tick))
        bridge.update()

    def _run_color(self, i: int, view: ViewLayer) -> render.ColorLayer:
        """The density's color from camera `i`'s view, made again when the view was or one of its settings changed."""
        color = cast(render.ColorLayer, self.L[ChainLayers.color][i])
        output: ViewOutput = view.output
        color.set_input(render.ColorInput(output.image, output.mask, view.timestamp, view.made))
        color.update()
        return color

    def _wire_fluid(self) -> None:
        """Each fluid's input, one injection per bridge, at full weight."""
        bridges: dict[int, render.Bridge2DLayer] = {i: cast(render.Bridge2DLayer, layer) for i, layer in self.L[ChainLayers.bridge].items()}
        for _fluid in self.L[ChainLayers.fluid].values():
            injections: list[render.Injection] = []
            for bridge in bridges.values():
                output: render.BridgeOutput = bridge.output
                injections.append(render.Injection(output.velocity, output.density, output.color, output.temperature,
                                                   output.acceleration, expansion=output.expansion))
            cast(render.Fluid2DLayer, _fluid).set_input(render.FluidInput(self._dt, injections))

    def _wire_monitors(self) -> None:
        """The shown flow monitors' input, every stage's ports; each monitor shows its own stage's."""
        monitors: list[render.Monitor2DLayer] = self._flow_monitors(self.viewports.shown)
        if not monitors:
            return
        for i, _view in self.L[ChainLayers.view].items():
            if i not in self.L[ChainLayers.color]:
                continue
            ports: dict[render.FlowStage, dict[str, Port]] = {
                render.FlowStage.VIEW: cast(ViewLayer, _view).ports,
                render.FlowStage.COLOR: cast(render.ColorLayer, self.L[ChainLayers.color][i]).ports,
                render.FlowStage.MOTION: cast(render.Motion2DLayer, self.L[ChainLayers.motion][i]).ports,
                render.FlowStage.BRIDGE: cast(render.Bridge2DLayer, self.L[ChainLayers.bridge][i]).ports,
                render.FlowStage.FLUID: cast(render.Fluid2DLayer, self.L[ChainLayers.fluid][i]).ports,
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
        if self.screen_recording.playing:
            self._draw_screen_recording(width, height)      # the held take over the main window, the output waiting
            return
        self.viewports_draw.draw(width, height)
        self._draw_screen_recording(width, height)

    def _draw_screen_recording(self, width: int, height: int) -> None:
        """The screen recording's tick, right after the main window is drawn."""
        self.screen_recording.set_input(render.ScreenRecordingInput(self.viewports_draw.output_sources(), width, height, self.frame_timestamp))
        self.screen_recording.update()

    def _monitor_size(self, monitor: render.Monitor) -> tuple[int, int]:
        """The shape `monitor` is drawn at: its shape layer's texture, the output's without one."""
        shape: ChainLayers | None = shape_of(ChainLayers(monitor.place))
        if shape is not None and 0 in self.L[shape]:
            texture: Texture = self.L[shape][0].texture
            if texture.allocated:
                return texture.width, texture.height
        return OUTPUT_WIDTH, OUTPUT_HEIGHT
