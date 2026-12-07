"""HD Trio render — layer graph for 3-camera fluid installation."""

from collections.abc import Sequence
from typing import cast

import numpy as np
from OpenGL.GL import GL_RGBA16F, GL_RGBA, GL_CLAMP_TO_BORDER, glViewport

from modules.gl import Shader, BlendState, clear_color, Texture, shaders
from modules.window import Render
from modules.board import HasFrames
from modules.camera import HasCameraStatus
from modules.flow import hold_tick
from modules.perception import Crops, Masks, PerceptionFrame
from modules.pose import Frame, Similarity, AngleMotion
from modules import render
from modules.utils import Rect, Point2f, Color

from ..board import RenderBoard
from ..settings import Layers, RenderSettings, ShowState, HdTrioWindowManagerSettings
from ..render_states import STATES, StateLayer
from ..intro_sequence import IntroSequencePlayer, SequenceDataProxy, FixedColorProxy
from .layers import CenterGeometry, CenterCamLayer, CenterMaskLayer, CenterForegroundLayer, BoxImageLayer, Motion2DLayer, Bridge2DLayer, \
                    Fluid2DLayer, MotionInput, BridgeInput, BridgeOutput, Injection, FluidInput


UPDATE_LAYERS: list[Layers] = [
    Layers.cam_image,
    Layers.cam_mask,
    Layers.cam_foreground,
    Layers.cam_crop,

    Layers.center_geometry,
    Layers.center_mask,
    Layers.center_foreground,
    Layers.center_pose,

    Layers.color_mask,
    Layers.motion,
    Layers.bridge,
    Layers.fluid,
    # Layers.composite, -> updated via the show's states
]

INTERFACE_LAYERS: list[Layers] = [
    Layers.tracker,
    Layers.cam_readings,
]

LARGE_LAYERS: list[Layers] = [
    Layers.motion,
    Layers.bridge,
    Layers.fluid,
    Layers.composite,
]

INTRO_STATES: tuple[ShowState, ...] = (ShowState.WHITE_POSE, ShowState.FLUID, ShowState.PRACTICE, ShowState.ENJOY_IN)    # the white example figure plays
FADE_TIME_STILL: float = 18.0   # s: the density's fade while the player stands still
FADE_TIME_RANGE: float = 14.0   # s: how much faster it fades at full motion
BORDER: Color = Color(0.4, 0.4, 0.4)    # the border around each panel in the main window, so a black layer shows
BORDER_WIDTH: float = 2.0       # px


class HDTrioRender(Render):
    def __init__(self, board: RenderBoard, settings: RenderSettings, window: HdTrioWindowManagerSettings,
                 sources: Sequence[HasCameraStatus], data_path: str = "") -> None:
        super().__init__(window)
        self.max_players: int = settings.max_players
        self.num_cams: int = settings.num_cams
        self.settings: RenderSettings = settings

        self.board: RenderBoard = board

        self._update_layers: list[Layers] = UPDATE_LAYERS
        self._interface_layers: list[Layers] = INTERFACE_LAYERS
        self._preview_layers: list[Layers] = settings.layer.select.preview
        self._draw_layers: list[Layers] = settings.layer.select.final

        self.L: dict[Layers, dict[int, render.LayerBase]] = {layer: {} for layer in Layers}
        self._states: dict[ShowState, list[StateLayer]] = {state: [] for state in STATES}

        # intro sequence overlay — shared objects must exist before the per-camera loop
        self._intro_proxy = SequenceDataProxy()
        self._intro_player = IntroSequencePlayer(settings.intro_sequence, self.num_cams, data_path=data_path)
        self._intro_color_proxy = FixedColorProxy(settings.intro_sequence)
        self._intro_geometries: dict[int, CenterGeometry] = {}

        center_masks: dict[int, Texture] = {}
        for i in range(self.num_cams):
            # One perception frame's image, and its player's mask, foreground and crop, cut at their box of it
            cam_image =     self.L[Layers.cam_image][i] =   render.PerceptionImageLayer()
            cam_mask =      self.L[Layers.cam_mask][i] =    BoxImageLayer(GL_CLAMP_TO_BORDER)
            cam_foreground = self.L[Layers.cam_foreground][i] = BoxImageLayer(GL_CLAMP_TO_BORDER, (0.0, 0.0, 0.0, 0.0))
            cam_crop =      self.L[Layers.cam_crop][i] =    BoxImageLayer()

            tracker_compositor = self.L[Layers.tracker][i] = render.TrackerCompositor(  i, self.board,      cam_image.texture,          settings.preview.tracker,   settings.colors)
            pose_compositor = self.L[Layers.pose][i] =      render.PoseCompositor(      i, self.board,      cam_image.texture, cam_crop, settings.preview.pose,      settings.colors)
            self.L[Layers.cam_readings][i] =                 render.CameraReadingsDraw(sources[i])

            center_geometry = self.L[Layers.center_geometry][i] = CenterGeometry(    i, self.board,     cam_image.texture,          settings.center.geometry)
            center_mask =   self.L[Layers.center_mask][i] = CenterMaskLayer(        i, center_geometry, cam_mask,               settings.center.mask)
            center_masks[i] = center_mask.texture
            center_cam =    self.L[Layers.center_cam][i] =  CenterCamLayer(         i, center_geometry, cam_image,          center_masks[i], settings.center.cam)
            center_foreground = self.L[Layers.center_foreground][i] = CenterForegroundLayer(i, center_geometry, cam_foreground, center_masks[i], False, settings.center.foreground, settings.colors)
            center_pose =   self.L[Layers.center_pose][i] = render.ViewPoseLayer(     i, center_geometry,                             settings.center.pose,       settings.colors)

            intro_geometry = self._intro_geometries[i] =     CenterGeometry(         i, cast(HasFrames, self._intro_proxy), cam_image.texture, settings.center.geometry)
            self.L[Layers.intro_pose][i] =                   render.ViewPoseLayer(     i, intro_geometry,                             settings.intro_sequence.pose, cast(render.ColorSettings, self._intro_color_proxy))

            ms_mask =       self.L[Layers.color_mask][i] =  render.SimilaritySilhouetteLayer(i, self.board,      center_foreground.texture, center_masks, settings.center.color,  settings.colors, self.max_players)
            self.L[Layers.motion][i] =                      Motion2DLayer(              settings.motion)
            self.L[Layers.bridge][i] =                      Bridge2DLayer(              settings.bridge)
            fluid =         self.L[Layers.fluid][i] =       Fluid2DLayer(               settings.fluid)

            self.L[Layers.composite][i] =                   render.LayerCompositor(                          [fluid, ms_mask],           settings.layer.composite)

            self.L[Layers.data_A_W][i]  = render.FeatureWindowLayer(i, self.board, settings.data.a, settings.colors)
            self.L[Layers.data_A_F][i]  = render.FeatureFrameLayer( i, self.board, settings.data.a, settings.colors)
            self.L[Layers.data_B_W][i]  = render.FeatureWindowLayer(i, self.board, settings.data.b, settings.colors)
            self.L[Layers.data_B_F][i]  = render.FeatureFrameLayer( i, self.board, settings.data.b, settings.colors)
            self.L[Layers.data_time][i] = render.MotionTimeDraw(i, self.board, settings.data_time)

            cam_layers = {layer: cam_dict[i] for layer, cam_dict in self.L.items() if i in cam_dict}
            for state, cls in STATES.items():
                self._states[state].append(cls(i, board, settings, cam_layers))

        # composition
        self.subdivision_rows: list[render.SubdivisionRow] = [
            render.SubdivisionRow(name='track',        columns=self.num_cams,    rows=1, src_aspect_ratio=1.0,  padding=Point2f(1.0, 1.0)),
            render.SubdivisionRow(name='preview',      columns=self.max_players, rows=1, src_aspect_ratio=9/16, padding=Point2f(1.0, 1.0)),
        ]
        self.subdivision: render.Subdivision                # made in allocate, at window 0's size

        # The length of each tick, the flow's dt, held to twice the mean tick (`hold_tick`)
        self._tick_mean: float | None = None
        self._dt: float = 1.0 / 60.0

        # The border around each panel in the main window
        self._border: shaders.StrokeRect = shaders.StrokeRect()

        self._prev_state: ShowState | None = None
        self._active_states: list[StateLayer] = []

    def on_window_resize(self, window: int, width: int, height: int) -> None:
        if window != 0:
            return
        self.subdivision = render.make_subdivision(self.subdivision_rows, width, height, True)
        self.allocate_window_renders()

    def allocate(self) -> None:
        self.subdivision = render.make_subdivision(self.subdivision_rows, *self.window_size(0), True)
        for layer_type, cam_dict in self.L.items():
            for layer in cam_dict.values():
                if layer_type in LARGE_LAYERS:
                    layer.allocate(1080 * 2, 1920 * 2, GL_RGBA16F)
                else:
                    layer.allocate(1080, 1920, GL_RGBA16F)
        self.allocate_window_renders()
        self._border.allocate()
        Shader.enable_hot_reload()

    def allocate_window_renders(self) -> None:
        for i in range(self.num_cams):
            w, h = self.subdivision.get_allocation_size('track', i)
            for layer_type in INTERFACE_LAYERS:
                self.L[layer_type][i].allocate(w, h, GL_RGBA)

    def deallocate(self) -> None:
        for cam_dict in self.L.values():
            for layer in cam_dict.values():
                layer.deallocate()
        self._border.deallocate()
        self._intro_player.close()

    # ========== The perception's frames ==========

    def _take_perception_frames(self) -> None:
        """Each camera's perception frames since the last tick, oldest first, into its layers: the image of the newest,
        and its player's mask, foreground and crop, the last kept where a frame's result did not run or the player's
        image was dropped, cleared where the frame has no player."""
        for i in range(self.num_cams):
            image = cast(render.PerceptionImageLayer, self.L[Layers.cam_image][i])
            mask = cast(BoxImageLayer, self.L[Layers.cam_mask][i])
            foreground = cast(BoxImageLayer, self.L[Layers.cam_foreground][i])
            crop = cast(BoxImageLayer, self.L[Layers.cam_crop][i])
            for frame in self.board.take_perception_frames(i):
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

    # ========== The flow's wiring ==========

    def _wire_flow(self) -> None:
        """Build each stage's input: a motion input per camera on its centered mask, with the capture
        time of the frame the mask was made from; a bridge input with the centered foreground as the
        picture behind the density and the temperature; a fluid input per screen with one injection
        per camera's bridge in the camera's track color, the own camera's at the player's motion,
        another's at the cross-camera similarity times `similarity_scale`."""
        dt: float = self._dt
        colors: list[Color] = self.settings.colors.track_colors
        bridges: dict[int, Bridge2DLayer] = {i: cast(Bridge2DLayer, layer) for i, layer in self.L[Layers.bridge].items()}

        for i, _motion in self.L[Layers.motion].items():
            motion = cast(Motion2DLayer, _motion)
            if i not in bridges:
                continue
            mask_view: render.LayerBase = self.L[Layers.center_mask][i]
            motion.set_input(MotionInput(mask_view.texture, mask_view.timestamp if isinstance(mask_view, render.HasCaptureTime) else None, dt))
            bridges[i].set_input(BridgeInput(motion.output.velocity, dt, self.L[Layers.center_foreground][i].texture))

        for i, _fluid in self.L[Layers.fluid].items():
            fluid = cast(Fluid2DLayer, _fluid)
            pose: Frame | None = self.board.get_frame(self.settings.stage, i)
            motion_value: float = float(pose[AngleMotion].value) if pose is not None and AngleMotion in pose else 0.0
            similarities: np.ndarray = (np.nan_to_num(pose[Similarity].values) if pose is not None and Similarity in pose
                                        else np.zeros(self.max_players)) * self.settings.similarity_scale
            # More motion, a faster fade
            self.settings.fluid.density.fade_time = FADE_TIME_STILL - motion_value ** 2 * FADE_TIME_RANGE
            injections: list[Injection] = []
            for j, bridge in bridges.items():
                output: BridgeOutput = bridge.output
                weight: float = motion_value if j == i else (float(similarities[j]) if j < len(similarities) else 0.0)
                color: Color = colors[j % len(colors)]
                injections.append(Injection(output.boundary_velocity, output.boundary_density, output.boundary_temperature, weight=weight, color=(color.r, color.g, color.b)))
            fluid.set_input(FluidInput(dt, injections))

    def update(self) -> None:
        if self.frame_interval > 0.0:
            self._dt, self._tick_mean = hold_tick(self.frame_interval, self._tick_mean)
        self._update_layers = UPDATE_LAYERS
        self._draw_layers = self.settings.layer.select.final
        self._preview_layers = self.settings.layer.select.preview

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
        self._wire_flow()

        # Layer updates
        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
        seen: set[Layers] = set()
        for layer_type in self._update_layers + self._interface_layers + self._draw_layers + self._preview_layers:
            if layer_type not in seen:
                seen.add(layer_type)
                for layer in self.L[layer_type].values():
                    layer.update()

        # Intro sequence overlay — tick player while the white example is on screen
        if state in INTRO_STATES:
            if prev_state not in INTRO_STATES:  # first frame of intro sequence
                self._intro_player.start(self.frame_timestamp)
            frames = self._intro_player.update(self.frame_timestamp)
            self._intro_proxy.set_frames(frames)
            for i in range(self.num_cams):
                self._intro_geometries[i].update()
                self.L[Layers.intro_pose][i].update()
        else:
            if self._intro_player.active:
                self._intro_player.stop()
            self._intro_proxy.clear()

        for layer in self.L[Layers.center_mask].values():
            if isinstance(layer, render.HasCaptureTime) and layer.timestamp is not None:
                self.set_drawn(layer.timestamp)

        # State composition — after layer updates so textures are fresh
        for s in self._active_states:
            s.update(progress)

    def draw(self, window: int, width: int, height: int) -> None:
        """Window 0 the operator's panels, windows 1-3 the cameras'."""
        if window == 0:
            self._draw_panels(width, height)
        else:
            self._draw_camera(window - 1)

    def _draw_panels(self, width: int, height: int) -> None:
        clear_color()

        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)

        for i in range(self.num_cams):
            track_rect: Rect = self.subdivision.get_rect('track', i)
            glViewport(int(track_rect.x), int(height - track_rect.y - track_rect.height), int(track_rect.width), int(track_rect.height))
            for layer_type in self._interface_layers:
                self.L[layer_type][i].draw()
            self._draw_border(track_rect.width, track_rect.height)

        for i in range(self.num_cams):
            preview_rect: Rect = self.subdivision.get_rect('preview', i)
            glViewport(int(preview_rect.x), int(height - preview_rect.y - preview_rect.height), int(preview_rect.width), int(preview_rect.height))
            for layer_type in self._preview_layers:
                self.L[layer_type][i].draw()
            self._draw_border(preview_rect.width, preview_rect.height)

    def _draw_border(self, width: float, height: float) -> None:
        """A border around the current viewport, `width` by `height` pixels."""
        if width <= 0 or height <= 0:
            return
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
        self._border.use(Rect(0.0, 0.0, 1.0, 1.0), BORDER, BORDER_WIDTH / width, BORDER_WIDTH / height)
        BlendState.pop()

    def _draw_camera(self, cam_id: int) -> None:
        """A camera's show, in its own window."""
        clear_color()

        if cam_id >= self.num_cams:
            return

        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.ADD)

        for layer_type in self._draw_layers:
            if cam_id in self.L[layer_type]:
                self.L[layer_type][cam_id].draw()

        BlendState.pop()
