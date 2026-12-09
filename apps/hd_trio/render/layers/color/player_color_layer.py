"""The color stage: the players' colors and what is made from them, per camera, between the view and the figure.

`PlayerColorInput` is what the render hands it each tick: the view's image and mask and what the view was made from.
`PlayerColorOutput` is what the stages after it take: `color`, one texel of the player's color (the settings'
`players`, by camera), which the bridge takes as the density's color; `mask`, the view's mask filled with the
player's color, which the similarity mask takes; and `foreground`, the view's image graded and colorized toward the
player's color (`Foreground`), the view's mask its alpha. It runs every tick, as the view does; its mask and
foreground are made again when the view is, or a setting they are made with changes (`made`), as low_flow's color
stage. It draws nothing; its monitors draw its ports."""

from dataclasses import dataclass
from typing import Annotated

from OpenGL.GL import GL_RGBA16F

from modules.flow import HasPorts, TextureKind
from modules.gl import BlendState, Fbo, Texture, shaders
from modules.render import StageLayer, StageOutput
from modules.utils import Color
from .foreground import Foreground
from ....settings import PlayerColorLayerSettings


@dataclass
class PlayerColorInput:
    """One camera's view for the color stage: `image` the view's image, `mask` the player's mask on it; `made` what
    the view was made from (the view's `made`), empty before its first."""
    image: Annotated[Texture, TextureKind.IMAGE]
    mask: Annotated[Texture, TextureKind.SCALAR]
    made: tuple


@dataclass
class PlayerColorOutput(StageOutput):
    """The color stage's textures: `color` the player's color, opaque, 1×1; `mask` the view's mask in the player's
    color, at the view's size; `foreground` the player graded and colorized, at the view's size, straight alpha."""
    color: Annotated[Texture, TextureKind.IMAGE]
    mask: Annotated[Texture, TextureKind.IMAGE]
    foreground: Annotated[Texture, TextureKind.IMAGE]


class PlayerColorLayer(StageLayer[PlayerColorInput, PlayerColorOutput]):
    """The color stage's layer for camera `cam_id`, in its player's color. Draws nothing."""

    def __init__(self, cam_id: int, settings: PlayerColorLayerSettings) -> None:
        super().__init__(settings)
        self.settings: PlayerColorLayerSettings = settings
        self._cam_id: int = cam_id

        self._foreground: Foreground = Foreground(settings.foreground, self.player_color)
        self._color: Fbo = Fbo()
        self._mask: Fbo = Fbo()
        self._color_fill: shaders.ColorFill = shaders.ColorFill()
        self._filled: Color | None = None       # the color the texel holds
        self._made: tuple | None = None         # the view and the settings the mask and the foreground were made from

    @property
    def output(self) -> PlayerColorOutput:
        return PlayerColorOutput(self._color, self._mask, self._foreground.image)

    def player_color(self) -> Color:
        """Camera `cam_id`'s player's color."""
        colors: list[Color] = self.settings.players.player_colors
        return colors[self._cam_id % len(colors)]

    def _components(self) -> dict[str, HasPorts]:
        return {'foreground': self._foreground}

    @property
    def texture(self) -> Texture:
        """The foreground, the shape the color's monitor is drawn in."""
        return self._foreground.image

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._foreground.allocate(width, height, internal_format)
        self._color.allocate(1, 1, GL_RGBA16F)
        self._mask.allocate(width, height, internal_format)
        self._color_fill.allocate()
        self._filled = None
        self._made = None

    def deallocate(self) -> None:
        self._foreground.deallocate()
        self._color.deallocate()
        self._mask.deallocate()
        self._color_fill.deallocate()
        super().deallocate()

    def reset(self) -> None:
        self._foreground.clear()
        self._mask.clear()
        self._filled = None
        self._made = None

    def draw(self) -> None:
        """A stage draws nothing; a monitor draws its textures."""

    def _update(self) -> None:
        """The player's color into its texel when it changed; the view's mask filled with it and the view's image
        colorized when the view was made again or a setting changed, both forgotten when the view was cleared."""
        color: Color = self.player_color()
        if color != self._filled and self._color.allocated:
            self._color.clear(color.r, color.g, color.b, 1.0)
            self._filled = color

        input: PlayerColorInput | None = self._input
        if input is None:
            return
        if not input.made:
            if self._made is not None:
                self.reset()
            return
        made: tuple = (input.made, self._foreground.made_with)
        if made == self._made:
            return
        self._made = made
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        self._mask.begin()
        self._color_fill.use(input.mask, Color(color.r, color.g, color.b))
        self._mask.end()
        BlendState.pop()
        self._foreground.process(input.image, input.mask)
