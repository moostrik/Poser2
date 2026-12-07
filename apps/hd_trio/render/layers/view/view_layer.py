"""The view stage: the flow's view of a frame, centered on the player, the stage before the color.

`ViewInput` is the frame as the render hands it each tick: the camera image (the perception frame's, taken into GL by
its layer) with its capture time, and its player's mask cut at its box, with that box and its capture time.
`ViewOutput` is what the motion and the bridge read. The view's window (`ViewWindow`) follows the player's pose each
tick; `ViewMask` cuts the mask at it and `ViewCrop` the image, masked by it, so the view moves with the player.
"""

# Standard library imports
from dataclasses import dataclass
from typing import Annotated

# Local application imports
from modules.board import HasFrames
from modules.flow import HasPorts, TextureKind
from modules.gl import Texture
from modules.render import StageLayer, StageOutput
from modules.utils import Rect
from ....settings import ViewLayerSettings
from .view_window import ViewWindow
from .view_crop import ViewCrop
from .view_mask import ViewMask


@dataclass
class ViewInput:
    """One camera's frame for the view stage: `image` the camera image and `timestamp` its capture time (None: no
    frame yet); `mask` its player's mask, cut at `mask_box` of the camera image, made from the capture at
    `mask_timestamp`."""
    image: Annotated[Texture, TextureKind.IMAGE]
    timestamp: float | None
    mask: Annotated[Texture, TextureKind.SCALAR]
    mask_box: Rect | None
    mask_timestamp: float | None


@dataclass
class ViewOutput(StageOutput):
    """The view's textures, at the view's size: `image` the centered color, `mask` where the player is."""
    image: Annotated[Texture, TextureKind.IMAGE]
    mask: Annotated[Texture, TextureKind.SCALAR]


class ViewLayer(StageLayer[ViewInput, ViewOutput]):
    """The view stage's layer for camera `cam_id`: its window reads the player's pose from `board`, on `image`, the
    camera image. Its ports are its parts' textures under their names, the input's and the outputs. Draws nothing."""

    def __init__(self, cam_id: int, board: HasFrames, image: Texture, settings: ViewLayerSettings) -> None:
        super().__init__(settings)
        self.settings: ViewLayerSettings = settings

        self._window: ViewWindow = ViewWindow(cam_id, board, image, settings.window)
        self._mask: ViewMask = ViewMask(settings.mask)
        self._crop: ViewCrop = ViewCrop(settings.crop)

        self._timestamp: float | None = None        # the capture time of the image the view holds
        self._mask_timestamp: float | None = None   # the capture time of the mask it holds

    # ========== What it hands out ==========

    @property
    def output(self) -> ViewOutput:
        return ViewOutput(self._crop.image, self._mask.mask)

    def _components(self) -> dict[str, HasPorts]:
        return {'mask': self._mask, 'crop': self._crop}

    @property
    def texture(self) -> Texture:
        """The view's image, the shape the view's monitor is drawn in."""
        return self._crop.image

    @property
    def window(self) -> ViewWindow:
        """The window the view shows, which the show's layers on the view read too."""
        return self._window

    @property
    def timestamp(self) -> float | None:
        """The capture time of the image the view holds, None without one."""
        return self._timestamp

    @property
    def mask_timestamp(self) -> float | None:
        """The capture time of the mask the view holds, None without one."""
        return self._mask_timestamp

    # ========== Lifecycle ==========

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._crop.allocate(width, height, internal_format)
        self._mask.allocate(width, height)

    def deallocate(self) -> None:
        self._crop.deallocate()
        self._mask.deallocate()
        super().deallocate()

    def reset(self) -> None:
        self._crop.clear()
        self._mask.clear()
        self._timestamp = None
        self._mask_timestamp = None

    def draw(self) -> None:
        """A stage draws nothing; a monitor draws its textures."""

    # ========== Processing ==========

    def _update(self) -> None:
        """The window from the pose, then the mask and the image cut at it; all cleared when the pose went."""
        input: ViewInput | None = self._input
        if input is None:
            return
        window: ViewWindow = self._window
        window.update()
        if window.lost:
            self.reset()
            return
        if not window.ready:
            return
        if input.mask.allocated:
            self._mask_timestamp = input.mask_timestamp
            self._mask.place(window, input.mask, input.mask_box)
        if input.image.allocated:
            self._timestamp = input.timestamp
            self._crop.crop(window, input.image, self._mask.mask)
