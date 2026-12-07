"""ViewCrop: the camera image cut at the view's window, blended over time and masked."""

# Local application imports
from modules.flow import Port, TextureKind
from modules.gl import Fbo, SwapFbo, Texture, shaders
from .view_window import ViewWindow
from ....settings import ViewCropSettings


class ViewCrop:
    """`crop` draws the camera image's part the window turns and cuts (`cut`), blends it over time with the ones before
    (`blend`, `blend_factor`) and masks it with the view's mask (`masked`, with `use_mask`); `image` is the last of
    them it made."""

    def __init__(self, settings: ViewCropSettings) -> None:
        self.settings: ViewCropSettings = settings

        self._cut: Fbo = Fbo()
        self._blend: SwapFbo = SwapFbo()
        self._masked: Fbo = Fbo()
        self._image: Fbo | SwapFbo = self._masked

        self._mix_shader = shaders.Mix()
        self._mask_shader = shaders.MaskApply()

    @property
    def image(self) -> Texture:
        """The view's image: the masked one, or the blended one without the mask; the SwapFbo itself, always its
        newest image."""
        return self._image

    @property
    def ports(self) -> dict[str, Port]:
        return {'cut': Port(self._cut, TextureKind.IMAGE), 'blend': Port(self._blend, TextureKind.IMAGE),
                'masked': Port(self._masked, TextureKind.IMAGE)}

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._cut.allocate(width, height, internal_format)
        self._blend.allocate(width, height, internal_format)
        self._masked.allocate(width, height, internal_format)
        self._mix_shader.allocate()
        self._mask_shader.allocate()

    def deallocate(self) -> None:
        self._cut.deallocate()
        self._blend.deallocate()
        self._masked.deallocate()
        self._mix_shader.deallocate()
        self._mask_shader.deallocate()

    def clear(self) -> None:
        """Nothing in view: every buffer cleared, the blend's both."""
        self._cut.clear(0.0, 0.0, 0.0, 0.0)
        self._blend.clear(0.0, 0.0, 0.0, 0.0)
        self._blend.swap()
        self._blend.clear(0.0, 0.0, 0.0, 0.0)
        self._masked.clear(0.0, 0.0, 0.0, 0.0)

    def crop(self, window: ViewWindow, source: Texture, mask: Texture) -> None:
        """`source`, the camera image, cut at `window`, blended, and masked by `mask`, the view's."""
        # Cleared first: a source with transparent pixels must not leave the last frame showing through them.
        self._cut.clear(0.0, 0.0, 0.0, 0.0)
        self._cut.begin()
        source.draw(src=window.source_quad(source))
        self._cut.end()

        self._blend.swap()
        self._blend.clear(0.0, 0.0, 0.0, 0.0)
        self._blend.begin()
        self._mix_shader.use(self._blend.back, self._cut, self.settings.blend_factor)
        self._blend.end()

        if self.settings.use_mask:
            self._masked.clear(0.0, 0.0, 0.0, 0.0)
            self._masked.begin()
            self._mask_shader.use(self._blend, mask, self.settings.mask_opacity)
            self._masked.end()
            self._image = self._masked
        else:
            self._image = self._blend
