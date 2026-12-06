"""The view stage: the flow's view of a frame, the stage before the motion.

`ViewInput` is the frame as the app hands it each tick: its color image and its depth on the camera image's view
(the uploader's, taken into GL by the capture's source layers), its capture time and the
camera frame it came from.
`ViewOutput` is what the color stage and the motion read. The view runs its steps in order, each once, each a part
with its own textures: `ViewCrop`, the box in 3D and who (the image inside its sides, and the camera's depth inside
the box on the depth's own pixels); `ViewMask`, where (that depth's outline moved onto the image's by the guided
filter, He 2010, the one outline); and `ViewDepth`, how far (the depth upscaled to the view once where it is the
player's and the mask is, then filled across the mask by push-pull, so the mask and the depth agree). The view is
made again when a new capture comes in, told by its capture time, or when a setting it is made with changes
(`made`).
"""

# Standard library imports
import logging
import math
from dataclasses import dataclass
from typing import Annotated

# Local application imports
from modules.camera import CameraFrame, straight_field
from modules.flow import DepthView, Domain, HasPorts, Port, TextureKind, depth_step, fixed_window, view_span
from modules.gl import BlendState, Texture
from modules.render import StageLayer, StageOutput
from modules.utils import Rect
from ....settings import ViewCropSettings, ViewLayerSettings
from .view_crop import ViewCrop
from .view_depth import ViewDepth
from .view_mask import ViewMask

logger = logging.getLogger(__name__)

FIELD_LOG_STEP: float = 0.1     # ° the field moves before the view logs it again


@dataclass
class ViewInput:
    """One camera's frame for the view stage: `image` its color, `depth` its metres (0 for none, None without a
    depth camera), both on the camera image's view; `timestamp` its capture time, the capture's identity (None: no
    frame yet); `camera_frame` the camera frame the image was uploaded from, whose lens and reprojection give the
    image's field, or None."""
    image: Annotated[Texture, TextureKind.IMAGE]
    depth: Annotated[Texture | None, TextureKind.DEPTH]
    timestamp: float | None
    camera_frame: CameraFrame | None = None


@dataclass
class ViewOutput(StageOutput):
    """The view's textures, at the view's size, in the order the view makes them: `image` the cropped color, `mask`
    the player's shape on the image's edges, `depth` the player's metres wherever the mask is, as the motion
    measures z from them."""
    image: Annotated[Texture, TextureKind.IMAGE]
    mask: Annotated[Texture, TextureKind.SCALAR]
    depth: Annotated[DepthView, TextureKind.DEPTH]


class ViewLayer(StageLayer[ViewInput, ViewOutput]):
    """The view stage's layer, its window cut to the flow's domain. The metres an L spans come from the field of the image it shows
    (`straight_field`), taken from its camera frame at each capture. Its ports are its parts' textures
    under their names, the input's, and the outputs no part holds. Draws nothing."""

    def __init__(self, settings: ViewLayerSettings, domain: Domain) -> None:
        super().__init__(settings)
        self.settings: ViewLayerSettings = settings
        self._domain: Domain = domain                   # the flow's domain, the window cut to its shape
        self._field: float = math.nan                   # the shown image's horizontal field (°); NaN without a lens
        self._logged_field: float | None = None         # the field last logged, NaN for a missing lens; None, none yet

        self._crop: ViewCrop = ViewCrop(settings.crop)
        self._mask: ViewMask = ViewMask(settings.mask)
        self._depth: ViewDepth = ViewDepth(settings.crop)

        self._window: Rect = Rect(0.0, 0.0, 1.0, 1.0)  # the box's sides, uv on the camera image, rows down
        self._grid_size: tuple[int, int] = (0, 0)       # the depth's grid, its samples on the camera image
        self._made: tuple | None = None                 # the frame and the settings the view was made from
        self._timestamp: float | None = None

    # ========== What it hands out ==========

    @property
    def output(self) -> ViewOutput:
        box: ViewCropSettings = self.settings.crop
        depth: DepthView = DepthView(self._depth.depth, view_span(self._window, self._field, self._domain), depth_step(self._window, self._grid_size),
                                     box.near, box.far)
        return ViewOutput(self._crop.image, self._mask.mask, depth)

    @property
    def ports(self) -> dict[str, Port]:
        """The stage's ports, the input's depth a depth in the box's range, so a monitor draws its colormap."""
        ports: dict[str, Port] = super().ports
        if 'input.depth' in ports:
            box: ViewCropSettings = self.settings.crop
            ports['input.depth'] = Port(ports['input.depth'].texture, TextureKind.DEPTH, depth_range=(box.near, box.far))
        return ports

    def _components(self) -> dict[str, HasPorts]:
        return {'crop': self._crop, 'mask': self._mask, 'depth': self._depth}

    @property
    def texture(self) -> Texture:
        """The view's image, the shape the view's monitor is drawn in."""
        return self._crop.image

    @property
    def timestamp(self) -> float | None:
        """The capture time of the capture the view holds, None before the first."""
        return self._timestamp

    @property
    def made(self) -> tuple:
        """The capture and the settings the view was made from, so a stage after it makes its own again when they
        change; empty before the first."""
        return self._made or ()

    @property
    def window(self) -> Rect:
        """The part of the camera image the view shows, uv with rows down."""
        return self._window

    # ========== Lifecycle ==========

    def allocate(self, width: int, height: int, internal_format: int | None = None) -> None:
        self._crop.allocate(width, height)
        self._mask.allocate(width, height)
        self._depth.allocate(width, height)
        self._made = None

    def deallocate(self) -> None:
        self._crop.deallocate()
        self._mask.deallocate()
        self._depth.deallocate()
        super().deallocate()

    def reset(self) -> None:
        self._crop.clear()
        self._mask.clear()
        self._depth.clear()
        self._made = None
        self._timestamp = None

    def draw(self) -> None:
        """A stage draws nothing; a monitor draws its textures."""

    # ========== Processing ==========

    def _update(self) -> None:
        input: ViewInput | None = self._input
        if input is None:
            return
        if input.timestamp is None:
            if self._timestamp is not None:
                self.reset()
            return
        image: Texture = input.image
        view: Texture = self._crop.image
        if not image.allocated or not view.allocated:
            return
        s: ViewLayerSettings = self.settings
        made: tuple = (input.timestamp, image.width, image.height, view.width, view.height, self._crop.made_with,
                       self._mask.made_with)
        if made == self._made:
            return
        self._made = made
        self._timestamp = input.timestamp
        self._take_field(input.camera_frame, image.width)

        self._window = fixed_window(s.crop.center_x, s.crop.center_y, s.crop.height, self._domain.aspect, image.width / image.height)
        roi: Rect = self._window
        depth: Texture | None = input.depth if input.depth is not None and input.depth.allocated else None
        self._grid_size = (depth.width, depth.height) if depth is not None else (0, 0)

        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)

        # Who, where, how far, each once: the box's image and the depth inside it on the depth's own pixels, that
        # depth's outline moved onto the image's (the mask), the depth upscaled to the view where it is the player's
        # and the mask is, then filled across the mask, so the mask and the depth agree
        self._crop.crop(image, depth, roi)
        self._mask.guide(view, self._crop.depth, roi, self._grid_size[1])
        self._depth.upscale(depth, roi, self._mask.mask)

        BlendState.pop()

    def _take_field(self, frame: CameraFrame | None, width: int) -> None:
        """The field of the image the view shows, from its camera frame's lens and reprojection; logged when it
        moves `FIELD_LOG_STEP`, and as an error when the frame brings no lens, which leaves the view without metres."""
        field: float = straight_field(frame.reprojection, frame.intrinsics, width) if frame is not None else math.nan
        self._field = field
        logged: float | None = self._logged_field
        if math.isnan(field):
            if logged is None or not math.isnan(logged):
                logger.error('view: the frame brings no lens, so the view has no metres')
            self._logged_field = field
        elif logged is None or math.isnan(logged) or abs(field - logged) >= FIELD_LOG_STEP:
            logger.info(f'view field {field:.2f} deg across {width} px')
            self._logged_field = field
