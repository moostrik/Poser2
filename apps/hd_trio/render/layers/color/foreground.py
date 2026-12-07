"""Foreground: the player's image cut at the view's window and colorized (`Colorize`), the color stage's part."""

# Local application imports
from modules.flow import Port, TextureKind
from modules.gl import Fbo, Texture, BlendState, shaders
from modules.render import ColorSettings
from modules.utils import Color, Rect
from ..view import ViewWindow
from .colorize import Colorize
from ....settings import ForegroundSettings


class Foreground:
    """`cut` draws the player's foreground, on the camera image or cut at a box of it, at the window (`cut`) and
    colorizes it (`look`), the view's mask as its alpha; `image` is the result. With `premultiply` the source is a
    whole image, and the mask multiplies it right after the cut-out, so the look starts from the player's colors on
    black as from a masked source (RVM's is)."""

    def __init__(self, cam_id: int, settings: ForegroundSettings, color_settings: ColorSettings,
                 premultiply: bool = False) -> None:
        self.settings: ForegroundSettings = settings
        self._cam_id: int = cam_id
        self._color_settings: ColorSettings = color_settings
        self._premultiply: bool = premultiply

        self._cut: Fbo = Fbo()
        self._premultiplied: Fbo = Fbo()        # the cut-out times the mask, with `premultiply`
        self._look: Colorize = Colorize(cam_id, settings, color_settings)

        self._premultiply_shader = shaders.MaskMultiply()

    @property
    def image(self) -> Texture:
        """The colorized foreground; the SwapFbo itself, always its newest image."""
        return self._look.texture

    @property
    def made_with(self) -> tuple:
        """The settings its image is made with, the track color included, so its owner makes it again when one
        changes."""
        s: ForegroundSettings = self.settings
        colors: list[Color] = self._color_settings.track_colors
        return (s.enabled, s.blend_factor, s.exposure, s.gamma, s.offset, s.contrast, s.saturation, s.levels,
                s.smoothness, s.colorize, s.sharpen, s.use_mask, colors[self._cam_id % len(colors)])

    @property
    def ports(self) -> dict[str, Port]:
        return {'cut': Port(self._cut, TextureKind.IMAGE), 'look': Port(self._look.texture, TextureKind.IMAGE)}

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._cut.allocate(width, height, internal_format)
        if self._premultiply:
            self._premultiplied.allocate(width, height, internal_format)
            self._premultiply_shader.allocate()
        self._look.allocate(width, height, internal_format)

    def deallocate(self) -> None:
        self._cut.deallocate()
        self._premultiplied.deallocate()
        self._premultiply_shader.deallocate()
        self._look.deallocate()

    def clear(self) -> None:
        """Forget what the look's temporal blend holds."""
        self._look.clear()

    def cut(self, window: ViewWindow, source: Texture, box: Rect | None, mask: Texture) -> None:
        """`source`, the foreground, cut at `window`, `box` the box of the camera image it is cut at (None: on the
        camera image), colorized with `mask` as its alpha."""
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)

        self._cut.begin()
        source.draw(src=window.source_quad(source, box))
        self._cut.end()

        # A whole image: the player's colors on black, as a masked source arrives
        cut: Texture = self._cut
        if self._premultiply and mask.allocated:
            self._premultiplied.begin()
            self._premultiply_shader.use(self._cut, mask)
            self._premultiplied.end()
            cut = self._premultiplied

        BlendState.pop()
        self._look.process(cut, mask)
