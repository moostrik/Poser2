"""The camera's monitor: the inference frame's color image, and the tracker's areas over it."""

from OpenGL.GL import GL_RGBA16F

from modules import render
from modules.gl import Fbo, BlendState, Texture, clear_color
from modules.tracker import PerCamTrackerSettings, PlayerGates, player_gates
from ....settings import CameraMonitorSettings


class CameraMonitorLayer(render.LayerBase):
    """The inference frame's `image` and over it, as `settings.areas` says, the areas of the `tracker`'s settings; drawn
    again with each new frame."""

    def __init__(self, image: render.InferenceFrameImageLayer, settings: CameraMonitorSettings,
                 tracker: PerCamTrackerSettings) -> None:
        self._image: render.InferenceFrameImageLayer = image
        self.settings: CameraMonitorSettings = settings
        self._tracker: PerCamTrackerSettings = tracker
        self._fbo: Fbo = Fbo()
        self._areas: render.PlayerAreasDraw = render.PlayerAreasDraw()
        self._drawn: tuple | None = None

    @property
    def texture(self) -> Texture:
        return self._fbo

    def allocate(self, width: int | None = None, height: int | None = None, internal_format: int | None = None) -> None:
        assert width is not None and height is not None
        self._fbo.allocate(width, height, GL_RGBA16F)
        self._areas.allocate(width, height)
        self._drawn = None

    def deallocate(self) -> None:
        self._fbo.deallocate()
        self._areas.deallocate()

    def update(self) -> None:
        gates: PlayerGates | None = player_gates(self._tracker) if self.settings.areas else None
        drawn: tuple = (self._image.timestamp, gates)
        if drawn == self._drawn or not self._fbo.allocated or not self._image.texture.allocated:
            return
        self._drawn = drawn
        self._areas.gates = gates
        self._areas.aspect_ratio = self._image.texture.width / self._image.texture.height
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        self._fbo.begin()
        clear_color()
        self._image.texture.draw()
        self._areas.draw()
        self._fbo.end()
        BlendState.pop()
