"""Foreground: the view's image colorized (`Colorize`), the view's mask as its alpha, the color stage's part."""

# Local application imports
from modules.flow import Port, TextureKind
from modules.gl import Texture
from modules.render import ColorSettings
from modules.utils import Color
from .colorize import Colorize
from ....settings import ForegroundSettings


class Foreground:
    """`process` colorizes the view's image, the view's mask as its alpha (straight); `image` is the result."""

    def __init__(self, cam_id: int, settings: ForegroundSettings, color_settings: ColorSettings) -> None:
        self.settings: ForegroundSettings = settings
        self._cam_id: int = cam_id
        self._color_settings: ColorSettings = color_settings
        self._look: Colorize = Colorize(cam_id, settings, color_settings)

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
        return {'look': Port(self._look.texture, TextureKind.IMAGE)}

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._look.allocate(width, height, internal_format)

    def deallocate(self) -> None:
        self._look.deallocate()

    def clear(self) -> None:
        """Forget what the look's temporal blend holds."""
        self._look.clear()

    def process(self, image: Texture, mask: Texture) -> None:
        """`image`, the view's, colorized with `mask`, the view's, as its alpha."""
        self._look.process(image, mask)
