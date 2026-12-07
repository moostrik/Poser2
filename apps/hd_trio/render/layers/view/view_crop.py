"""ViewCrop: the camera image cut at the view's window, at the view's size."""

# Third-party imports
from OpenGL.GL import GL_RGBA16F

# Local application imports
from modules.flow import Port, TextureKind
from modules.gl import Fbo, Texture
from .view_window import ViewWindow


class ViewCrop:
    """`crop` writes the camera image's part the window turns and cuts; its own texture."""

    def __init__(self) -> None:
        self._image: Fbo = Fbo()

    @property
    def image(self) -> Texture:
        return self._image

    @property
    def ports(self) -> dict[str, Port]:
        return {'image': Port(self._image, TextureKind.IMAGE)}

    def allocate(self, width: int, height: int) -> None:
        self._image.allocate(width, height, GL_RGBA16F)

    def deallocate(self) -> None:
        self._image.deallocate()

    def clear(self) -> None:
        self._image.clear(0.0, 0.0, 0.0, 0.0)

    def crop(self, window: ViewWindow, image: Texture) -> None:
        """`image`, the camera image, cut at `window`."""
        self._image.begin()
        image.draw(src=window.source_quad(image))
        self._image.end()
