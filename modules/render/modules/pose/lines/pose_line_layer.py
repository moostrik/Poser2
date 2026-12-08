""" Renders pose keypoints as lines into an offscreen buffer """

# Standard library imports
from typing import Callable, Protocol

# Local application imports
from modules.settings import Field, BaseSettings
from modules.board import HasFrames
from modules.gl import Fbo, Texture, clear_color
from modules.pose import Frame, Points2D, BBox
from ....layer_base import LayerBase
from ....data_cache import DataCache
from ....color_settings import ColorSettings
from ..shaders import PosePointLines as shader
from modules.utils import Color, Rect


class PointPlacement(Protocol):
    """A window that places a pose's points in a view, one that may turn: `place` takes points relative to their
    `box` on the camera image and gives them in the view, uv with rows down; `placement` is what that depends on, so a
    drawing of them is made again when it changes."""
    def place(self, points: Points2D, box: Rect) -> Points2D: ...
    @property
    def placement(self) -> tuple: ...


class PoseLineLayerSettings(BaseSettings):
    use_scores: Field[bool]  = Field(True, description="Use confidence scores for line opacity")
    use_bbox:   Field[bool]  = Field(False, description="Transform points to image space using bbox")
    color:      Field[Color] = Field(Color(1.0, 1.0, 1.0), description="Line color")


class PoseLineLayer(LayerBase):
    """A track's pose lines, drawn again when the pose, the window or the look changes. `track_id`, `stage`, `window`,
    `line_width` and `line_smooth` (pixels) are inputs its owner sets: in a `window` of the camera image, an upright
    rect in 0 to 1 of it, rows down, or a `PointPlacement`, the points lie where the image has them; without one their
    box fills the layer. Colored with the track's color of `color_settings`, else in the color `color` gives at each
    update, else in the settings' color."""

    def __init__(self, track_id: int, board: HasFrames, settings: PoseLineLayerSettings, color_settings: ColorSettings | None = None, *,
                 stage: int = 0, window: Rect | PointPlacement | None = None, line_width: float = 4.0, line_smooth: float = 2.0,
                 color: Callable[[], Color] | None = None) -> None:
        self.settings: PoseLineLayerSettings = settings
        self.stage: int = stage
        self.line_width: float = line_width
        self.line_smooth: float = line_smooth
        self.track_id: int = track_id
        self.window: Rect | PointPlacement | None = window
        self._color_settings: ColorSettings | None = color_settings
        self._color: Callable[[], Color] | None = color
        self._board: HasFrames = board
        self._fbo: Fbo = Fbo()
        self._data_cache: DataCache[Frame]= DataCache[Frame]()
        self._drawn: tuple | None = None        # the window and the look it drew with
        self._version: int = 0

        self._shader: shader = shader()

    @property
    def texture(self) -> Texture:
        return self._fbo

    @property
    def version(self) -> int:
        """How often it was allocated, drawn or cleared, so a layer that draws it draws again when it changed."""
        return self._version

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._fbo.allocate(width, height, internal_format)
        self._shader.allocate()
        self._drawn = None
        self._version += 1

    def deallocate(self) -> None:
        self._fbo.deallocate()
        self._shader.deallocate()

    def draw(self) -> None:
        if self._fbo.allocated:
            self._fbo.draw()

    def update(self) -> None:
        pose: Frame | None = self._board.get_frame(self.stage, self.track_id)
        self._data_cache.set(pose)

        if self._data_cache.lost:
            self._fbo.clear()
            self._version += 1

        s: PoseLineLayerSettings = self.settings
        color: tuple[float, float, float, float] = s.color.to_tuple()
        if self._color_settings is not None:
            colors = self._color_settings.track_color_tuples
            color = colors[self.track_id % len(colors)]
        elif self._color is not None:
            color = self._color().to_tuple()
        window: tuple | None = (None if self.window is None else tuple(self.window) if isinstance(self.window, Rect)
                                else self.window.placement)
        drawn: tuple = (window, self.line_width, self.line_smooth, color, s.use_scores, s.use_bbox)
        if pose is None or (self._data_cache.idle and drawn == self._drawn):
            return
        self._drawn = drawn
        self._version += 1

        # The points in the window, or on the image with use_bbox, or in their own box
        points = pose[Points2D]
        if isinstance(self.window, Rect):
            points = points.to_image(pose[BBox].to_rect()).to_window(self.window)
        elif self.window is not None:
            points = self.window.place(points, pose[BBox].to_rect())
        elif s.use_bbox:
            points = points.to_image(pose[BBox].to_rect())

        line_width: float = 1.0 / self._fbo.height * self.line_width
        line_smooth: float = 1.0 / self._fbo.height * self.line_smooth

        self._fbo.begin()
        clear_color()
        self._shader.use(points, line_width=line_width, line_smooth=line_smooth, color=color, use_scores=s.use_scores)
        self._fbo.end()
