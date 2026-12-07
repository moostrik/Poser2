"""The view stage: the flow's view of a frame, centered on the player, the stage before the color.

`ViewInput` is the frame as the render hands it each tick: the camera image (the perception frame's, taken into GL by
its layer) with its capture time, and its player's mask cut at its box, with that box and its capture time.
`ViewOutput` is what the color stage, the motion and the bridge read. The view's window (`ViewWindow`) follows the
player's pose each tick. `ViewCrop` cuts the image at it; `ViewMask` places RVM's mask at it and guides its edge onto
the view's image, so the image and the mask of one capture lie on each other. The view is made again when a new
capture comes in, told by its capture time, or when a setting it is made with changes (`made`).
"""

# Standard library imports
from dataclasses import dataclass
from typing import Annotated

# Local application imports
from modules.board import HasFrames
from modules.flow import HasPorts, TextureKind
from modules.gl import BlendState, Texture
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
        self._crop: ViewCrop = ViewCrop()
        self._mask: ViewMask = ViewMask(settings.mask)

        self._made: tuple | None = None             # the capture, the sizes and the settings the view was made from
        self._timestamp: float | None = None        # the capture time of the image the view holds
        self._mask_timestamp: float | None = None   # the capture time of the mask it holds

    # ========== What it hands out ==========

    @property
    def output(self) -> ViewOutput:
        return ViewOutput(self._crop.image, self._mask.mask)

    def _components(self) -> dict[str, HasPorts]:
        return {'crop': self._crop, 'mask': self._mask}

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

    @property
    def made(self) -> tuple:
        """The capture and the settings the view was made from, so a stage after it makes its own again when they
        change; empty before the first."""
        return self._made or ()

    # ========== Lifecycle ==========

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._crop.allocate(width, height)
        self._mask.allocate(width, height)
        self._made = None

    def deallocate(self) -> None:
        self._crop.deallocate()
        self._mask.deallocate()
        super().deallocate()

    def reset(self) -> None:
        self._crop.clear()
        self._mask.clear()
        self._made = None
        self._timestamp = None
        self._mask_timestamp = None

    def draw(self) -> None:
        """A stage draws nothing; a monitor draws its textures."""

    # ========== Processing ==========

    def _update(self) -> None:
        """The window from the pose every tick; the image cut at it and the mask placed at it once per capture; all
        cleared when the pose went."""
        input: ViewInput | None = self._input
        if input is None:
            return
        window: ViewWindow = self._window
        window.update()
        if window.lost:
            self.reset()
            return
        image: Texture = input.image
        view: Texture = self._crop.image
        if not window.ready or input.timestamp is None or not image.allocated or not view.allocated:
            return
        made: tuple = (input.timestamp, input.mask_timestamp, image.width, image.height, view.width, view.height,
                       self._mask.made_with)
        if made == self._made:
            return
        self._made = made
        self._timestamp = input.timestamp

        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        self._crop.crop(window, image)
        BlendState.pop()
        if input.mask.allocated:
            self._mask_timestamp = input.mask_timestamp
            self._mask.place(window, input.mask, input.mask_box, view)
