"""The color stage: the density's color, the player's track color, between the view and the motion.

`TrackColorInput` is what the render hands it each tick, `ColorOutput` what the bridge takes: one texel of the
player's track color, flat over the density. It fills the texel again when the color changes or after a reset. It
draws nothing; its monitors draw its ports."""

from dataclasses import dataclass

from OpenGL.GL import GL_RGBA16F

from modules.gl import Fbo, Texture
from modules.render import ColorOutput, StageLayer, StageLayerSettings
from modules.utils import Color


@dataclass
class TrackColorInput:
    """One camera's color for the color stage: `color`, its player's track color."""
    color: Color


class TrackColorLayer(StageLayer[TrackColorInput, ColorOutput]):
    """The color stage's layer: its output a 1×1 texture of the track color, opaque, whatever size it is allocated at.
    Draws nothing."""

    def __init__(self, settings: StageLayerSettings) -> None:
        super().__init__(settings)
        self._color: Fbo = Fbo()
        self._filled: Color | None = None       # the color the texture holds

    @property
    def output(self) -> ColorOutput:
        return ColorOutput(self._color)

    @property
    def texture(self) -> Texture:
        return self._color

    def allocate(self, width: int | None = None, height: int | None = None, internal_format: int | None = None) -> None:
        self._color.allocate(1, 1, GL_RGBA16F)
        self._filled = None

    def deallocate(self) -> None:
        self._color.deallocate()
        super().deallocate()

    def reset(self) -> None:
        self._filled = None

    def draw(self) -> None:
        """A stage draws nothing; a monitor draws its textures."""

    def _update(self) -> None:
        input: TrackColorInput | None = self._input
        if input is None or not self._color.allocated or input.color == self._filled:
            return
        self._color.clear(input.color.r, input.color.g, input.color.b, 1.0)
        self._filled = input.color
