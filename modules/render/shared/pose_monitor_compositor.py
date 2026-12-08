"""The pose monitor: a stage's pose, drawn in a window of the camera image, and its features over it."""

from enum import IntEnum
from typing import Callable, Protocol

from modules.board import HasFrames, HasWindows
from modules.gl import Fbo, Texture, clear_color
from modules.pose import FrameDict
from modules.settings import BaseSettings, Field, Group
from modules.utils import Color, Rect
from ..layer_base import LayerBase
from ..modules.pose import DataLayerSettings, FeatureFrameLayer, FeatureWindowLayer, PointPlacement, PoseLineLayer, PoseLineLayerSettings


class PoseFeatures(IntEnum):
    """The features the pose monitor draws over the pose."""
    NONE = 0
    FRAME = 1       # the current frame's
    WINDOW = 2      # the window's, over time


class PoseMonitorLineSettings(PoseLineLayerSettings):
    """The pose monitor's lines; the window places them."""
    use_scores:  Field[bool]  = Field(False, description="Use confidence scores for line opacity")
    use_bbox:    Field[bool]  = Field(False, visible=False, saved=False)
    color:       Field[Color] = Field(Color(1.0, 1.0, 1.0), description="Line color")
    line_width:  Field[float] = Field(3.0, min=0.5, max=10.0, description="Line width (pixels)")
    line_smooth: Field[float] = Field(0.0, min=0.0, max=5.0, description="Line edge softness (pixels)")


class PoseMonitorSettings(BaseSettings):
    """The pose monitor: the pose stage it draws and the features over it, how each is drawn in
    its group. An app names its stages in `stage`."""
    stage:    Field[int]          = Field(0, description="The pose stage drawn")
    features: Field[PoseFeatures] = Field(PoseFeatures.NONE, description="The features drawn over the pose")

    lines: Group[PoseMonitorLineSettings] = Group(PoseMonitorLineSettings, description="The pose's lines")
    data:  Group[DataLayerSettings]       = Group(DataLayerSettings, share=[stage], description="The features over the pose")


class PoseMonitorBoard(HasFrames, HasWindows, Protocol):
    """The slice of the board this needs: the poses and their features' windows."""


def lowest_track_id(poses: FrameDict, cam_id: int) -> int | None:
    """The lowest track id of camera `cam_id`'s poses; None without one."""
    return min((track_id for track_id, pose in poses.items() if pose.cam_id == cam_id), default=None)


class PoseMonitorCompositor(LayerBase):
    """The pose of camera `cam_id`'s player, the lowest track id, at `settings.stage`, drawn in a window of the camera
    image (`set_window`), and `settings.features` its features over it. Without an image of its own it lies over any
    layer that shows the window. The lines are drawn in the color `line_color` gives, without it in their own; a feature
    drawn per track in the players' colors `track_colors` gives, without it in the plot's own."""

    def __init__(self, cam_id: int, board: PoseMonitorBoard, settings: PoseMonitorSettings,
                 line_color: Callable[[], Color] | None = None, track_colors: Callable[[], list[Color]] | None = None) -> None:
        self.settings: PoseMonitorSettings = settings
        self._cam_id: int = cam_id
        self._board: PoseMonitorBoard = board
        self._lines: PoseLineLayer = PoseLineLayer(cam_id, board, settings.lines, window=Rect(0.0, 0.0, 1.0, 1.0),
                                                   color=line_color)
        self._features: dict[PoseFeatures, FeatureFrameLayer | FeatureWindowLayer] = {
            PoseFeatures.FRAME:  FeatureFrameLayer(cam_id, board, settings.data, track_colors),
            PoseFeatures.WINDOW: FeatureWindowLayer(cam_id, board, settings.data, track_colors),
        }
        self._fbo: Fbo = Fbo()
        self._drawn: tuple[PoseFeatures, int] | None = None     # what the Fbo holds: the features and the lines' version

    @property
    def texture(self) -> Texture:
        return self._fbo

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._fbo.allocate(width, height, internal_format)
        for layer in (self._lines, *self._features.values()):
            layer.allocate(width, height, internal_format)
        self._drawn = None

    def deallocate(self) -> None:
        self._fbo.deallocate()
        for layer in (self._lines, *self._features.values()):
            layer.deallocate()

    def set_window(self, window: Rect | PointPlacement) -> None:
        """The part of the camera image it draws the pose in: an upright rect in 0 to 1 of it, rows down, or a window
        that places the points itself, one that turns."""
        self._lines.window = window

    def update(self) -> None:
        s: PoseMonitorSettings = self.settings
        lines: PoseLineLayer = self._lines
        track_id: int | None = lowest_track_id(self._board.get_frames(s.stage), self._cam_id)
        if track_id is not None:        # without a player the last one's id stays, and its missing pose clears the lines
            lines.track_id = track_id
            for layer in self._features.values():
                layer.track_id = track_id
        lines.stage = s.stage
        lines.line_width = s.lines.line_width
        lines.line_smooth = s.lines.line_smooth
        shown: list[LayerBase] = [lines]
        features: PoseFeatures = PoseFeatures(s.features)
        if features != PoseFeatures.NONE:
            shown.append(self._features[features])
        for layer in shown:
            layer.update()
        drawn: tuple[PoseFeatures, int] = (features, lines.version)
        if features == PoseFeatures.NONE and drawn == self._drawn:
            return
        self._drawn = drawn
        self._fbo.begin()
        clear_color()
        for layer in shown:
            layer.draw()
        self._fbo.end()
