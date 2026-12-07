"""An image cut at a box of the camera image, as a layer."""

# Third-party imports
import torch
from OpenGL.GL import GL_CLAMP_TO_EDGE

# Local application imports
from modules.render import LayerBase
from modules.gl import Tensor, Texture
from modules.utils import Rect


class BoxImageLayer(LayerBase):
    """An image cut at a box of the camera image (a crop, its mask, its foreground), with that box and the capture time
    of the frame it was made from. Its owner sets it (`set_image`); the next update takes it into GL."""

    def __init__(self, wrap: int = GL_CLAMP_TO_EDGE, border_color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)) -> None:
        self._image: Tensor = Tensor(wrap=wrap, border_color=border_color)
        self._next: tuple[torch.Tensor | None, Rect | None, float | None] | None = None     # the image the next update takes in
        self._tensor: torch.Tensor | None = None    # the image it holds
        self._box: Rect | None = None
        self._timestamp: float | None = None

    @property
    def texture(self) -> Texture:
        return self._image

    @property
    def box(self) -> Rect | None:
        """The box of the camera image the image it holds was cut at, uv (rows down); None without one."""
        return self._box

    @property
    def timestamp(self) -> float | None:
        """The capture time of the frame the image it holds was made from; None without one."""
        return self._timestamp

    def set_image(self, image: torch.Tensor | None, box: Rect | None, timestamp: float | None) -> None:
        """The image the next update takes in, cut at `box`; None clears it. Main thread."""
        self._next = (image, box, timestamp)

    def deallocate(self) -> None:
        if self._image.allocated:
            self._image.deallocate()

    def update(self) -> None:
        if self._next is None:
            return
        image, box, timestamp = self._next
        self._next = None
        if image is None:
            if self._tensor is not None:
                self._image.clear()
            self._tensor, self._box, self._timestamp = None, None, None
            return
        if image is self._tensor:
            return
        # Handed on written; its memory is kept from being reused until this stream's copy is done
        image.record_stream(torch.cuda.current_stream())
        self._image.set_tensor(image)
        self._image.update()
        self._tensor, self._box, self._timestamp = image, box, timestamp
