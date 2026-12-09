"""Foreground, the color stage's part: the view's colors blended over time, cel shaded, their hue shifted toward the
camera's player's color, sharpened, and the view's mask as alpha."""

# Standard library imports
from typing import Callable

# Local application imports
from modules.flow import Port, TextureKind
from modules.gl import SwapFbo, Texture, BlendState, shaders
from modules.utils import Color
from ....settings import ForegroundSettings
from .shaders import CelShade


class Foreground:
    """`process` grades the view's image and colorizes it toward the color `color` gives, the view's mask as its alpha
    (straight); `image` is the result; `clear` forgets what the temporal blend holds."""

    def __init__(self, settings: ForegroundSettings, color: Callable[[], Color]) -> None:
        self.settings: ForegroundSettings = settings
        self._color: Callable[[], Color] = color

        self._blend_fbo: SwapFbo = SwapFbo()
        self._effect_fbo: SwapFbo = SwapFbo()

        self._mix_shader = shaders.Mix()
        self._cel_shade_shader = CelShade()
        self._colorize_shader = shaders.Colorize()
        self._sharpen_shader = shaders.Sharpen()
        self._mask_shader = shaders.MaskApply()

    @property
    def image(self) -> Texture:
        """The colorized foreground; the SwapFbo itself, always its newest image."""
        return self._effect_fbo

    @property
    def made_with(self) -> tuple:
        """The settings its image is made with, the player's color included, so its owner makes it again when one
        changes."""
        s: ForegroundSettings = self.settings
        return (s.enabled, s.blend_factor, s.exposure, s.gamma, s.offset, s.contrast, s.saturation, s.levels,
                s.smoothness, s.colorize, s.sharpen, s.use_mask, self._color())

    @property
    def ports(self) -> dict[str, Port]:
        return {'blend': Port(self._blend_fbo, TextureKind.IMAGE)}

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._blend_fbo.allocate(width, height, internal_format)
        self._effect_fbo.allocate(width, height, internal_format)
        self._mix_shader.allocate()
        self._cel_shade_shader.allocate()
        self._colorize_shader.allocate()
        self._sharpen_shader.allocate()
        self._mask_shader.allocate()

    def deallocate(self) -> None:
        self._blend_fbo.deallocate()
        self._effect_fbo.deallocate()
        self._mix_shader.deallocate()
        self._cel_shade_shader.deallocate()
        self._colorize_shader.deallocate()
        self._sharpen_shader.deallocate()
        self._mask_shader.deallocate()

    def clear(self) -> None:
        """Forget what the temporal blend holds."""
        self._blend_fbo.clear(0.0, 0.0, 0.0, 0.0)
        self._blend_fbo.swap()
        self._blend_fbo.clear(0.0, 0.0, 0.0, 0.0)

    def process(self, image: Texture, mask: Texture) -> None:
        """`image`, the view's, colorized, with `mask`, the view's, as its alpha where `use_mask`; `image` as it is
        while not `enabled`."""
        s: ForegroundSettings = self.settings
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)

        if not s.enabled:
            self._effect_fbo.swap()
            self._effect_fbo.begin()
            image.draw()
            self._effect_fbo.end()
            BlendState.pop()
            return

        self._blend_fbo.swap()
        self._blend_fbo.begin()
        self._mix_shader.use(self._blend_fbo.back, image, s.blend_factor)
        self._blend_fbo.end()

        self._effect_fbo.swap()
        self._effect_fbo.begin()
        self._cel_shade_shader.use(self._blend_fbo, s.exposure, s.gamma, s.offset, s.contrast, s.levels, s.smoothness, s.saturation)
        self._effect_fbo.end()

        if s.colorize > 0.0:
            self._effect_fbo.swap()
            self._effect_fbo.begin()
            self._colorize_shader.use(self._effect_fbo.back, self._color(), s.colorize)
            self._effect_fbo.end()

        if s.sharpen > 0.0:
            self._effect_fbo.swap()
            self._effect_fbo.begin()
            self._sharpen_shader.use(self._effect_fbo.back, s.sharpen)
            self._effect_fbo.end()

        if mask.allocated and s.use_mask:
            self._effect_fbo.swap()
            self._effect_fbo.begin()
            self._mask_shader.use(self._effect_fbo.back, mask)
            self._effect_fbo.end()

        BlendState.pop()
