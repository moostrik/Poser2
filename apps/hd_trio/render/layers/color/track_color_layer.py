"""The color stage: hd_trio's color system, between the view and the motion.

`TrackColorInput` is what the render hands it each tick: the player's foreground, cut at its box, and the view's mask.
`TrackColorOutput` is what the stages after it take: `color`, the density's color, one texel of the player's track
color, which the bridge takes, and `foreground`, the player colorized toward it (`Foreground`), which the silhouette
takes. It runs every tick, as the view does; its foreground is made again when the view or the foreground's capture
changes, or a setting it is made with (`made`), so it lies on the view's mask. It draws nothing; its monitors draw its
ports."""

from dataclasses import dataclass
from typing import Annotated

from OpenGL.GL import GL_RGBA16F

from modules.flow import HasPorts, TextureKind
from modules.gl import Fbo, Texture
from modules.render import ColorSettings, StageLayer, StageOutput
from modules.utils import Color, Rect
from ..view import ViewWindow
from .foreground import Foreground
from ....settings import TrackColorLayerSettings


@dataclass
class TrackColorInput:
    """One camera's input for the color stage: `foreground` the player's foreground, cut at `foreground_box` of the
    camera image (None: on the camera image), made from the capture at `foreground_timestamp`; `mask` the view's
    mask; `made` what the view was made from (the view's `made`)."""
    foreground: Annotated[Texture, TextureKind.IMAGE]
    foreground_box: Rect | None
    foreground_timestamp: float | None
    mask: Annotated[Texture, TextureKind.SCALAR]
    made: tuple


@dataclass
class TrackColorOutput(StageOutput):
    """The color stage's textures: `color` the density's color, the track color, opaque, 1×1; `foreground` the
    player colorized, at the view's size."""
    color: Annotated[Texture, TextureKind.IMAGE]
    foreground: Annotated[Texture, TextureKind.IMAGE]


class TrackColorLayer(StageLayer[TrackColorInput, TrackColorOutput]):
    """The color stage's layer for camera `cam_id`, its foreground cut at the view's `window`; its track color from
    `color_settings`. Draws nothing."""

    def __init__(self, cam_id: int, window: ViewWindow, settings: TrackColorLayerSettings,
                 color_settings: ColorSettings) -> None:
        super().__init__(settings)
        self.settings: TrackColorLayerSettings = settings
        self._cam_id: int = cam_id
        self._window: ViewWindow = window
        self._color_settings: ColorSettings = color_settings

        self._foreground: Foreground = Foreground(cam_id, settings, color_settings)
        self._color: Fbo = Fbo()
        self._filled: Color | None = None       # the color the texel holds
        self._made: tuple | None = None         # the view, the capture and the settings the foreground was made from

    @property
    def output(self) -> TrackColorOutput:
        return TrackColorOutput(self._color, self._foreground.image)

    def _components(self) -> dict[str, HasPorts]:
        return {'foreground': self._foreground}

    @property
    def texture(self) -> Texture:
        """The colorized foreground, the shape the color's monitor is drawn in."""
        return self._foreground.image

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._foreground.allocate(width, height, internal_format)
        self._color.allocate(1, 1, GL_RGBA16F)
        self._filled = None
        self._made = None

    def deallocate(self) -> None:
        self._foreground.deallocate()
        self._color.deallocate()
        super().deallocate()

    def reset(self) -> None:
        self._foreground.clear()
        self._filled = None
        self._made = None

    def draw(self) -> None:
        """A stage draws nothing; a monitor draws its textures."""

    def _update(self) -> None:
        """The track color into its texel when it changed; the foreground cut at the window and colorized when the
        view or the foreground's capture changed, its look forgotten when the pose went."""
        colors: list[Color] = self._color_settings.track_colors
        color: Color = colors[self._cam_id % len(colors)]
        if color != self._filled and self._color.allocated:
            self._color.clear(color.r, color.g, color.b, 1.0)
            self._filled = color

        window: ViewWindow = self._window
        if window.lost:
            self._foreground.clear()
            self._made = None
        input: TrackColorInput | None = self._input
        if input is None or not window.ready or not input.foreground.allocated or not input.made:
            return
        made: tuple = (input.made, input.foreground_timestamp, self._foreground.made_with)
        if made == self._made:
            return
        self._made = made
        self._foreground.cut(window, input.foreground, input.foreground_box, input.mask)
