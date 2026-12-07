"""ViewMask: where the player is in the view: RVM's mask placed at the view's window, 0 around its box."""

# Third-party imports
import torch
from OpenGL.GL import GL_CLAMP_TO_BORDER, GL_R16F

# Local application imports
from modules.flow import Port, TextureKind
from modules.gl import Fbo, Tensor, Texture, BlendState
from modules.perception import segmentation
from .view_window import ViewWindow


class ViewMask:
    """`place` draws RVM's mask, cut at a box of the camera image, at the view's window, 0 around it; none, 0 all
    over. Its own texture."""

    def __init__(self) -> None:
        self._mask: Fbo = Fbo()
        self._source: Tensor = Tensor(wrap=GL_CLAMP_TO_BORDER, border_color=(0.0, 0.0, 0.0, 0.0))  # RVM's mask, taken into GL

    @property
    def mask(self) -> Texture:
        return self._mask

    @property
    def ports(self) -> dict[str, Port]:
        return {'mask': Port(self._mask, TextureKind.SCALAR)}

    def allocate(self, width: int, height: int) -> None:
        self._mask.allocate(width, height, GL_R16F)
        self._mask.clear()

    def deallocate(self) -> None:
        self._mask.deallocate()
        if self._source.allocated:
            self._source.deallocate()

    def clear(self) -> None:
        self._mask.clear()

    def place(self, window: ViewWindow, mask: segmentation.Image | None) -> None:
        """RVM's `mask` at its box, in the view at `window`."""
        self._mask.clear()
        if mask is None or mask.box is None or mask.mask is None:
            return
        # Handed on written; its memory is kept from being reused until this stream's copy is done
        mask.mask.record_stream(torch.cuda.current_stream())
        self._source.set_tensor(mask.mask)
        self._source.update()
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        self._mask.begin()
        self._source.draw(src=window.source_quad(self._source, mask.box))
        self._mask.end()
        BlendState.pop()
