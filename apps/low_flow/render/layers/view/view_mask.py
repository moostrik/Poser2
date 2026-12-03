"""ViewMask: where the player is in the view: RVM's mask placed in the view's window, or the camera's mask over the frame
cut at the window and its edge moved onto the view's image by the guided filter."""

# Third-party imports
import numpy as np
import torch
from OpenGL.GL import GL_R16F, GL_RG32F, GL_RGBA32F

# Local application imports
from modules.flow import Port, TextureKind
from modules.gl import Fbo, BlendState, Image, SwapFbo, Tensor, Texture, shaders
from modules.perception import segmentation
from modules.utils import Rect
from ....settings import ViewMaskSettings


class ViewMask:
    """`place` draws RVM's mask into the view at the box its crop was cut at, 0 around it; `guide` cuts the camera's
    mask over the frame at the view's window and moves its edge onto the view's image (the guided filter, He 2010);
    none, 0 all over. Its own texture."""

    def __init__(self, settings: ViewMaskSettings) -> None:
        self.settings: ViewMaskSettings = settings
        self._mask: Fbo = Fbo()
        self._source: Tensor = Tensor()     # RVM's mask, taken into GL
        self._frame: Image = Image()        # the camera's mask over the frame, taken into GL
        self._cut: Fbo = Fbo()              # the camera's mask in the view's window, before the filter
        self._products: SwapFbo = SwapFbo()             # the guided filter's products and their means (32-bit: a variance)
        self._coefficients: SwapFbo = SwapFbo()         # its coefficients a, b and their means
        self._guided_shader: shaders.GuidedFilter = shaders.GuidedFilter()

    @property
    def mask(self) -> Texture:
        return self._mask

    @property
    def ports(self) -> dict[str, Port]:
        return {'cut': Port(self._cut, TextureKind.SCALAR), 'mask': Port(self._mask, TextureKind.SCALAR)}

    @property
    def made_with(self) -> tuple:
        """The settings its texture is made with, so its owner makes it again when one changes."""
        s: ViewMaskSettings = self.settings
        return (s.guided_radius, s.edge_contrast)

    def allocate(self, width: int, height: int) -> None:
        for fbo in (self._mask, self._cut):
            fbo.allocate(width, height, GL_R16F)
        self._mask.clear()
        self._products.allocate(width, height, GL_RGBA32F)
        self._coefficients.allocate(width, height, GL_RG32F)
        self._guided_shader.allocate()

    def deallocate(self) -> None:
        for fbo in (self._mask, self._cut, self._products, self._coefficients):
            fbo.deallocate()
        for texture in (self._source, self._frame):
            if texture.allocated:
                texture.deallocate()
        self._guided_shader.deallocate()

    def clear(self) -> None:
        self._mask.clear()

    def place(self, mask: segmentation.Image | None, window: Rect) -> None:
        """RVM's `mask` at its box, in the view whose window on the camera image is `window` (uv, rows down)."""
        self._mask.clear()
        if mask is None or mask.box is None or mask.mask is None:
            return
        # Handed on written; its memory is kept from being reused until this stream's copy is done
        stream: torch.cuda.Stream = torch.cuda.current_stream()
        mask.mask.record_stream(stream)
        self._source.set_tensor(mask.mask)
        self._source.update()
        box: Rect = mask.box
        placed: Rect = Rect((box.x - window.x) / window.width, (box.y - window.y) / window.height,
                            box.width / window.width, box.height / window.height)
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        self._mask.begin()
        self._source.draw(dst=placed)
        self._mask.end()
        BlendState.pop()

    def guide(self, mask: np.ndarray, window: Rect, image: Texture) -> None:
        """The camera's `mask` over the frame (uint8, 255 where the player is) across `window`, its window on the camera
        image (uv, rows down), its edge moved to `image`'s, the view's: the radius in the view's pixels, the filter's ε
        `edge_contrast` squared, a variance of the image's brightness. With no radius the cut mask itself."""
        s: ViewMaskSettings = self.settings
        radius: int = round(s.guided_radius)
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        self._frame.set_from_image(mask)
        cut: Fbo = self._cut if radius > 0 else self._mask
        cut.begin()
        self._frame.draw(src=window)
        cut.end()
        if radius > 0:
            products, coefficients = self._products, self._coefficients
            products.begin()
            self._guided_shader.products(image, self._cut)
            products.end()
            for fbo in (products, coefficients):
                if fbo is coefficients:
                    coefficients.begin()
                    self._guided_shader.coefficients(products, s.edge_contrast ** 2)
                    coefficients.end()
                for horizontal in (True, False):
                    fbo.swap()
                    fbo.begin()
                    self._guided_shader.box(fbo.back, horizontal, radius)
                    fbo.end()
            self._mask.begin()
            self._guided_shader.output(coefficients, image)
            self._mask.end()
        BlendState.pop()
