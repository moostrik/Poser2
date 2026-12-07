"""The perception monitor, what the camera delivered: the perception frame's color, its depth in a colormap, or the depth over
the color, and over them the tracker's boxes, the player selector's areas and a stage's pose points."""

from enum import IntEnum
from collections.abc import Callable
from typing import Protocol

from OpenGL.GL import GL_RGBA16F

from modules.board import HasCameraTracklets, HasFrames, HasTracklets
from modules.camera import CameraTracklet, TrackingStatus, Tracklet
from modules.gl import BlendState, Colormap, Fbo, Texture, clear_color
from modules.pose import FrameDict
from modules.settings import BaseSettings, Field
from modules.perception import PlayerGates
from modules.utils import Color
from ..layer_base import LayerBase
from ..modules.flow import DepthColormap, DepthDrawMode
from ..modules.perception import PerceptionDepthLayer, PerceptionImageLayer
from ..modules.pose import PoseDraw, PoseDrawSettings
from ..modules.tracker import PlayerAreasDraw, TrackletDraw

POSE_LINE_WIDTH: float = 2.0        # pixels
POSE_OFF: int = -1                  # `PerceptionMonitorSettings.pose` without a pose
NOBODY: Color = Color(0.5, 0.5, 0.5, 0.33)      # a box that is no player
FOUND: Color = Color(0.0, 1.0, 0.0, 0.33)       # a player's box
LOST: Color = Color(1.0, 0.0, 0.0, 0.33)        # a lost player's


class PerceptionMonitorView(IntEnum):
    """What the perception monitor shows of the perception frame."""
    COLOR = 0       # its color image
    DEPTH = 1       # its depth, in the colormap
    BOTH = 2        # its depth in the colormap over its color image


DRAW_MODES: dict[PerceptionMonitorView, DepthDrawMode] = {PerceptionMonitorView.DEPTH: DepthDrawMode.COLOR,
                                                          PerceptionMonitorView.BOTH: DepthDrawMode.OVER_IMAGE}


class PerceptionMonitorSettings(BaseSettings):
    """The perception monitor: the color, the depth or both, the depth in `colormap` from the view's near to its far, and
    the tracker's boxes, the player selector's areas and a stage's pose over them. An app names its stages in `pose`."""
    view:      Field[PerceptionMonitorView] = Field(PerceptionMonitorView.BOTH, description="What is drawn: the color, the depth or both")
    colormap:  Field[Colormap] = Field(Colormap.JET, description="The depth's colors, from the view's near to its far")
    tracklets: Field[bool]     = Field(True, description="The tracker's boxes: a player green, lost red, no player grey")
    areas:     Field[bool]     = Field(True, description="The player selector's areas and smallest boxes: enter white, stay dashed white")
    pose:      Field[int]      = Field(0, description="The pose stage drawn, or off")


class DepthRange(Protocol):
    """The depths the monitor colors, its view's front and back (m)."""
    near: Field[float]
    far:  Field[float]


class PerceptionMonitorBoard(HasFrames, HasCameraTracklets, HasTracklets[None], Protocol):
    """The slice of the board this needs: the poses, the camera's tracklets and the tracker's players."""


def tracklet_color(tracklet: CameraTracklet, player: Tracklet[None] | None) -> Color:
    """A box's color: whether its player is found or lost, or grey without a player."""
    if player is None:
        return NOBODY
    return LOST if TrackingStatus.LOST in (tracklet.status, player.status) else FOUND


class PerceptionMonitorLayer(LayerBase):
    """The perception frame's `image` and `depth` as `settings.view` says, the depth on a log scale over `depth_range`
    (without a depth, the image), and over them, as `settings` says, camera `cam_id`'s boxes, the pose's points and the
    areas of the selector's `gates`, the camera's or the PC's as they are now; drawn again with each new frame, with new tracklets, players and poses, and with
    a changed setting."""

    def __init__(self, cam_id: int, board: PerceptionMonitorBoard, image: PerceptionImageLayer, settings: PerceptionMonitorSettings,
                 gates: Callable[[], PlayerGates], *, depth: PerceptionDepthLayer | None = None,
                 depth_range: DepthRange | None = None) -> None:
        self._cam_id: int = cam_id
        self._board: PerceptionMonitorBoard = board
        self._image: PerceptionImageLayer = image
        self._depth: PerceptionDepthLayer | None = depth
        self._depth_range: DepthRange | None = depth_range
        self.settings: PerceptionMonitorSettings = settings
        self._gates: Callable[[], PlayerGates] = gates
        self._fbo: Fbo = Fbo()
        self._tracklets: TrackletDraw = TrackletDraw(cam_id, board, self._tracklet_color)
        self._pose: PoseDraw = PoseDraw(cam_id, board, PoseDrawSettings(), line_width=POSE_LINE_WIDTH)
        self._areas: PlayerAreasDraw = PlayerAreasDraw()
        self._depth_colormap: DepthColormap = DepthColormap()
        self._players: dict[int, Tracklet[None]] = {}           # the camera's, by device id
        self._drawn: tuple | None = None
        self._drawn_tracklets: list[CameraTracklet] | None = None
        self._drawn_players: dict[int, Tracklet[None]] | None = None
        self._drawn_poses: FrameDict | None = None

    @property
    def texture(self) -> Texture:
        return self._fbo

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._fbo.allocate(width, height, GL_RGBA16F)
        self._depth_colormap.allocate()
        for layer in (self._tracklets, self._pose):
            layer.allocate(width, height, internal_format)
        self._areas.allocate(width, height)
        self._drawn = None

    def deallocate(self) -> None:
        self._fbo.deallocate()
        self._depth_colormap.deallocate()
        self._tracklets.deallocate()
        self._pose.deallocate()
        self._areas.deallocate()

    def update(self) -> None:
        s: PerceptionMonitorSettings = self.settings
        stage: int = int(s.pose)
        self._tracklets.update()
        if stage != POSE_OFF:
            self._pose.stage = stage
            self._pose.update()
        tracklets: list[CameraTracklet] = self._tracklets.tracklets
        players: dict[int, Tracklet[None]] = self._board.get_tracklets()
        poses: FrameDict | None = self._board.get_frames(stage) if stage != POSE_OFF else None
        view: PerceptionMonitorView = PerceptionMonitorView(s.view)
        depth_range: DepthRange | None = self._depth_range
        near, far = (depth_range.near, depth_range.far) if depth_range is not None else (0.0, 0.0)
        gates: PlayerGates | None = self._gates() if s.areas else None
        drawn: tuple = (self._image.timestamp, view, s.colormap, near, far, s.tracklets, gates, stage)
        if (drawn == self._drawn and tracklets is self._drawn_tracklets and players is self._drawn_players
                and poses is self._drawn_poses) or not self._fbo.allocated:
            return
        self._drawn = drawn
        self._drawn_tracklets = tracklets
        self._drawn_players = players
        self._drawn_poses = poses
        self._players = {player.device_id: player for player in players.values()
                         if player.cam_id == self._cam_id and not player.is_removed}
        self._areas.gates = gates
        if self._image.texture.allocated:
            self._areas.aspect_ratio = self._image.texture.width / self._image.texture.height
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        self._fbo.begin()
        clear_color()
        if self._depth is None or view == PerceptionMonitorView.COLOR:
            if self._image.texture.allocated:
                self._image.texture.draw()
        else:
            self._depth_colormap.use(self._depth.texture, self._image.texture, near, far, DRAW_MODES[view], s.colormap)
        if s.tracklets:
            BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
            self._tracklets.draw()
        self._areas.draw()
        if stage != POSE_OFF:
            BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
            self._pose.draw()
        self._fbo.end()
        BlendState.pop()

    def _tracklet_color(self, tracklet: CameraTracklet) -> Color:
        return tracklet_color(tracklet, self._players.get(tracklet.id))
