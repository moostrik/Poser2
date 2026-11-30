"""The camera's monitor: the inference frame's color, its depth in a colormap, or the depth over the color, and the tracker's areas
over them."""

from OpenGL.GL import GL_RGBA16F

from modules import render
from modules.gl import Fbo, BlendState, Texture, clear_color
from modules.tracker import PerCamTrackerSettings, PlayerGates, player_gates
from ....settings import CameraMonitorSettings, CameraMonitorView, ViewCropSettings

DRAW_MODES: dict[CameraMonitorView, render.DepthDrawMode] = {CameraMonitorView.DEPTH: render.DepthDrawMode.COLOR,
                                                       CameraMonitorView.BOTH: render.DepthDrawMode.OVER_IMAGE}


class CameraMonitorLayer(render.LayerBase):
    """The inference frame's `image` and `depth` as `settings.show` says, the depth on a log scale from the view's `near` to
    its `far` (`band`, the view's crop, its front and back), and over them, as `settings.areas` says, the areas of the
    `tracker`'s settings; drawn again with each new frame."""

    def __init__(self, image: render.InferenceFrameImageLayer, depth: render.InferenceFrameDepthLayer, settings: CameraMonitorSettings,
                 band: ViewCropSettings, tracker: PerCamTrackerSettings) -> None:
        self._image: render.InferenceFrameImageLayer = image
        self._depth: render.InferenceFrameDepthLayer = depth
        self.settings: CameraMonitorSettings = settings
        self._band: ViewCropSettings = band
        self._tracker: PerCamTrackerSettings = tracker
        self._fbo: Fbo = Fbo()
        self._areas: render.PlayerAreasDraw = render.PlayerAreasDraw()
        self._depth_colormap: render.DepthColormap = render.DepthColormap()
        self._drawn: tuple | None = None

    @property
    def texture(self) -> Texture:
        return self._fbo

    def allocate(self, width: int, height: int, internal_format: int | None = None) -> None:
        self._fbo.allocate(width, height, GL_RGBA16F)
        self._depth_colormap.allocate()
        self._areas.allocate(width, height)
        self._drawn = None

    def deallocate(self) -> None:
        self._fbo.deallocate()
        self._depth_colormap.deallocate()
        self._areas.deallocate()

    def update(self) -> None:
        s: CameraMonitorSettings = self.settings
        show: CameraMonitorView = CameraMonitorView(s.show)
        near, far = self._band.near, self._band.far
        gates: PlayerGates | None = player_gates(self._tracker) if s.areas else None
        drawn: tuple = (self._image.timestamp, show, s.colormap, near, far, gates)
        if drawn == self._drawn or not self._fbo.allocated:
            return
        self._drawn = drawn
        self._areas.gates = gates
        if self._image.texture.allocated:
            self._areas.aspect_ratio = self._image.texture.width / self._image.texture.height
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        self._fbo.begin()
        clear_color()
        if show == CameraMonitorView.COLOR:
            if self._image.texture.allocated:
                self._image.texture.draw()
        else:
            self._depth_colormap.use(self._depth.texture, self._image.texture, near, far, DRAW_MODES[show], s.colormap)
        self._areas.draw()
        self._fbo.end()
        BlendState.pop()
