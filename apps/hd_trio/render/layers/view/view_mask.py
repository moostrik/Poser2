"""ViewMask: the player's mask cut at the view's window, its edge guided by an image, blended over time, dilated and
blurred."""

# Standard library imports
import math

# Third-party imports
from OpenGL.GL import GL_R16F, GL_RG32F, GL_RGBA16F, GL_RGBA32F

# Local application imports
from modules.flow import Port, TextureKind
from modules.gl import Fbo, SwapFbo, Texture, BlendState, shaders
from modules.utils import Quad, Rect
from .view_window import ViewWindow
from ....settings import ViewMaskSettings


class ViewMask:
    """`place` cuts the mask, on the camera image or at a box of it, at the window (`unrefined`); a `guide`, an image
    on the camera image or a box of it, moves the mask's edge to where its own edges run (a guided filter, He et al.
    2010) over `guided_radius` of the source's pixels, where the image's brightness spreads more than `edge_contrast`,
    so a mask coarser than the image takes the image's outline instead of its own pixels; then it blends it over time
    (`blend`), antialiases, dilates or erodes and blurs it into `mask`."""

    def __init__(self, settings: ViewMaskSettings, guided: bool = False) -> None:
        """`guided`: it is handed a guide, and keeps the guided filter's buffers."""
        self.settings: ViewMaskSettings = settings
        self._guided: bool = guided

        self._roi: Fbo = Fbo()                          # the cut, then guided: what the blend takes
        self._unrefined: Fbo = Fbo()                    # the source's mask on the view as it comes
        self._blend: SwapFbo = SwapFbo()
        self._blur: SwapFbo = SwapFbo()                 # the antialias, the dilation and the blur
        self._mask: Fbo = Fbo()                         # the output, one buffer however many passes swapped the blur's
        self._guide: Fbo = Fbo()                        # the guide's ROI, the mask's view
        self._products: SwapFbo = SwapFbo()             # the guided filter's products and their means (32-bit: a variance)
        self._coefficients: SwapFbo = SwapFbo()         # its coefficients a, b and their means

        self._mix_shader = shaders.Mix()
        self._antialias_shader = shaders.MaskAntialias()
        self._dilate_shader = shaders.Dilate()
        self._erode_shader = shaders.Erode()
        self._blur_shader = shaders.Blur()
        self._guided_shader = shaders.GuidedFilter()

    @property
    def mask(self) -> Texture:
        return self._mask

    @property
    def unrefined(self) -> Texture:
        """The source's mask on the view as it comes: before the guide, the blend, the antialias and the blur."""
        return self._unrefined

    @property
    def ports(self) -> dict[str, Port]:
        return {'unrefined': Port(self._unrefined, TextureKind.SCALAR), 'blend': Port(self._blend, TextureKind.SCALAR),
                'mask': Port(self._mask, TextureKind.SCALAR)}

    def allocate(self, width: int, height: int) -> None:
        self._roi.allocate(width, height, GL_R16F)
        self._unrefined.allocate(width, height, GL_R16F)
        self._blend.allocate(width, height, GL_R16F)
        self._blur.allocate(width, height, GL_R16F)
        self._mask.allocate(width, height, GL_R16F)
        if self._guided:
            self._guide.allocate(width, height, GL_RGBA16F)
            self._products.allocate(width, height, GL_RGBA32F)
            self._coefficients.allocate(width, height, GL_RG32F)

        self._mix_shader.allocate()
        self._antialias_shader.allocate()
        self._dilate_shader.allocate()
        self._erode_shader.allocate()
        self._blur_shader.allocate()
        self._guided_shader.allocate()

    def deallocate(self) -> None:
        for fbo in (self._roi, self._unrefined, self._blend, self._blur, self._mask, self._guide, self._products,
                    self._coefficients):
            fbo.deallocate()
        for shader in (self._mix_shader, self._antialias_shader, self._dilate_shader, self._erode_shader,
                       self._blur_shader, self._guided_shader):
            shader.deallocate()

    def clear(self) -> None:
        """Nothing in view: the blend, the blur, the mask and the unrefined cleared."""
        self._blend.clear_all()
        self._blur.clear_all()
        self._mask.clear()
        self._unrefined.clear()

    def place(self, window: ViewWindow, source: Texture, box: Rect | None, guide: Texture | None = None,
              guide_box: Rect | None = None) -> None:
        """`source`, the mask, cut at `window`; `box` the box of the camera image it is cut at, None for one on the
        camera image; `guide`, the image whose edges it takes, with its own `guide_box`."""
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)

        # The source on the view, kept as it comes, and the ROI buffer the steps refine
        part: Quad = window.source_quad(source, box)
        self._unrefined.begin()
        source.draw(src=part)
        self._unrefined.end()
        self._roi.begin()
        self._unrefined.draw()
        self._roi.end()
        if guide is not None:
            self._guide_edge(window, guide, guide_box, self._view_per_source_pixel(part, source))

        # Temporal blending
        self._blend.swap()
        self._blend.begin()
        self._mix_shader.use(self._blend.back, self._roi, self.settings.blend_factor)
        self._blend.end()

        # Antialias into the blur's buffer
        self._blur.begin()
        self._antialias_shader.use(self._blend)
        self._blur.end()

        # Dilation or erosion, a pass a step
        steps: int = self.settings.dilation_steps
        for _ in range(abs(steps)):
            self._blur.swap()
            self._blur.begin()
            if steps > 0:
                self._dilate_shader.use(self._blur.back, 1.0)
            else:
                self._erode_shader.use(self._blur.back, 1.0)
            self._blur.end()

        # Blur, a horizontal and a vertical pass a step
        for _ in range(self.settings.blur_steps):
            for horizontal in (True, False):
                self._blur.swap()
                self._blur.begin()
                self._blur_shader.use(self._blur.back, horizontal, self.settings.blur_sigma)
                self._blur.end()

        # Copy to the output, so readers holding `mask` see this frame's result
        self._mask.begin()
        self._blur.draw()
        self._mask.end()

        BlendState.pop()

    def _view_per_source_pixel(self, part: Quad, source: Texture) -> float:
        """The view's pixels one pixel of the source spans: the view's height over the part's height in the source's
        pixels, its left edge's length."""
        source_rows: float = math.hypot((part.bottom_left.x - part.top_left.x) * source.width,
                                        (part.bottom_left.y - part.top_left.y) * source.height)
        return self._roi.height / source_rows if source_rows > 0.0 else 1.0

    def _guide_edge(self, window: ViewWindow, image: Texture, box: Rect | None, view_per_source_pixel: float) -> None:
        """The ROI's mask, its edge moved to the guide's (the guided filter): the products, their box means, the
        coefficients, their box means, the output, into the ROI buffer. The radius, in the source's pixels, is
        drawn in the view's; the filter's ε is `edge_contrast` squared, a variance of the image's brightness."""
        radius: int = round(self.settings.guided_radius * view_per_source_pixel)
        if radius < 1 or not self._guide.allocated or not image.allocated:
            return
        self._guide.begin()
        image.draw(src=window.source_quad(image, box))
        self._guide.end()

        products, coefficients = self._products, self._coefficients
        products.begin()
        self._guided_shader.products(self._guide, self._roi)
        products.end()
        for fbo in (products, coefficients):
            if fbo is coefficients:
                coefficients.begin()
                self._guided_shader.coefficients(products, self.settings.edge_contrast ** 2)
                coefficients.end()
            for horizontal in (True, False):
                fbo.swap()
                fbo.begin()
                self._guided_shader.box(fbo.back, horizontal, radius)
                fbo.end()
        self._roi.begin()
        self._guided_shader.output(coefficients, self._guide)
        self._roi.end()
