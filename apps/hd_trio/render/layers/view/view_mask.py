"""ViewMask: where the player is in the view: RVM's mask placed at the view's window, its edge moved onto the view's
image by the guided filter."""

# Third-party imports
from OpenGL.GL import GL_R16F, GL_RG32F, GL_RGBA32F

# Local application imports
from modules.flow import Port, TextureKind
from modules.gl import Fbo, SwapFbo, Texture, BlendState, shaders
from modules.utils import Rect
from .view_window import ViewWindow
from ....settings import ViewMaskSettings


class ViewMask:
    """`place` draws RVM's mask, cut at a box of the camera image, at the view's window, 0 around it (`cut`), and moves
    its edge onto the view's image (the guided filter, He 2010) into `mask`. Its own texture."""

    def __init__(self, settings: ViewMaskSettings) -> None:
        self.settings: ViewMaskSettings = settings
        self._mask: Fbo = Fbo()
        self._cut: Fbo = Fbo()                          # the mask at the window, before the filter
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
        self._guided_shader.deallocate()

    def clear(self) -> None:
        self._mask.clear()
        self._cut.clear()

    def place(self, window: ViewWindow, source: Texture, box: Rect | None, image: Texture) -> None:
        """`source`, RVM's mask, cut at `box` of the camera image (None: on the camera image), at `window`, its edge
        moved to `image`'s, the view's: the radius in the view's pixels, the filter's ε `edge_contrast` squared, a
        variance of the image's brightness. With no radius the placed mask itself."""
        s: ViewMaskSettings = self.settings
        radius: int = round(s.guided_radius)
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        cut: Fbo = self._cut if radius > 0 else self._mask
        cut.begin()
        source.draw(src=window.source_quad(source, box))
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
