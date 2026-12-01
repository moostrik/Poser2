"""The camera's monitor, what the camera delivered: the inference frame's color, its depth in a colormap, or the depth over
the color, and over them the tracker's boxes and areas and a stage's pose points."""

from enum import IntEnum
from typing import Protocol

from OpenGL.GL import GL_RGBA16F

from modules.board import HasCameraTracklets, HasFrames, HasTracklets
from modules.camera import CameraTracklet, TrackingStatus
from modules.gl import BlendState, Colormap, Fbo, Texture, clear_color
from modules.pose import FrameDict
from modules.settings import BaseSettings, Field
from modules.tracker import PerCamTrackerSettings, PlayerGates, Tracklet, player_gates
from modules.utils import Color
from ..color_settings import ColorSettings
from ..layer_base import LayerBase
from ..modules.flow import DepthColormap, DepthDrawMode
from ..modules.inference import InferenceFrameDepthLayer, InferenceFrameImageLayer
from ..modules.pose import PoseDraw, PoseDrawSettings
from ..modules.tracker import PlayerAreasDraw, TrackletDraw

POSE_LINE_WIDTH: float = 2.0        # pixels
POSE_OFF: int = -1                  # `CameraMonitorSettings.pose` without a pose
NOBODY: Color = Color(0.5, 0.5, 0.5, 0.33)      # a box that is no player
ALPHA: float = 0.33                 # a player's box
LOST_ALPHA: float = 0.12            # a lost player's, dimmed


class CameraMonitorView(IntEnum):
    """What the camera's monitor shows of the inference frame."""
    COLOR = 0       # its color image
    DEPTH = 1       # its depth, in the colormap
    BOTH = 2        # its depth in the colormap over its color image


DRAW_MODES: dict[CameraMonitorView, DepthDrawMode] = {CameraMonitorView.DEPTH: DepthDrawMode.COLOR,
                                                      CameraMonitorView.BOTH: DepthDrawMode.OVER_IMAGE}


class CameraMonitorSettings(BaseSettings):
    """The camera's monitor: the color, the depth or both, the depth in `colormap` from the view's near to its far, and
    the tracker's boxes, its areas and a stage's pose over them. An app names its stages in `pose`."""
    show:      Field[CameraMonitorView] = Field(CameraMonitorView.BOTH, description="What is shown: the color, the depth or both")
    colormap:  Field[Colormap] = Field(Colormap.JET, description="The depth's colors, from the view's near to its far")
    tracklets: Field[bool]     = Field(True, description="The tracker's boxes: a player's in their color, grey for no player")
    areas:     Field[bool]     = Field(True, description="The tracker's areas and smallest boxes: enter yellow, stay cyan")
    pose:      Field[int]      = Field(0, description="The pose stage drawn, or off")


class DepthRange(Protocol):
    """The depths the monitor colors, its view's front and back (m)."""
    near: Field[float]
    far:  Field[float]


class CameraMonitorBoard(HasFrames, HasCameraTracklets, HasTracklets[None], Protocol):
    """The slice of the board this needs: the poses, the camera's tracklets and the tracker's players."""


def tracklet_color(tracklet: CameraTracklet, player: Tracklet[None] | None, colors: list[Color]) -> Color:
    """A box's color: the player's it is, dimmed while lost, or grey without one."""
    if player is None or player.track_id is None:
        return NOBODY
    r, g, b, _ = colors[player.track_id % len(colors)].to_tuple()
    lost: bool = TrackingStatus.LOST in (tracklet.status, player.status)
    return Color(r, g, b, LOST_ALPHA if lost else ALPHA)


class CameraMonitorLayer(LayerBase):
    """The inference frame's `image` and `depth` as `settings.show` says, the depth on a log scale over `depth_range`
    (without a depth, the image), and over them, as `settings` says, camera `cam_id`'s boxes and the pose's points, a
    player's in their color of `colors`, and the areas of the `tracker`'s settings; drawn again with each new frame,
    with new tracklets, players and poses, and with a changed setting."""

    def __init__(self, cam_id: int, board: CameraMonitorBoard, image: InferenceFrameImageLayer, settings: CameraMonitorSettings,
                 tracker: PerCamTrackerSettings, colors: ColorSettings, *, depth: InferenceFrameDepthLayer | None = None,
                 depth_range: DepthRange | None = None) -> None:
        self._cam_id: int = cam_id
        self._board: CameraMonitorBoard = board
        self._image: InferenceFrameImageLayer = image
        self._depth: InferenceFrameDepthLayer | None = depth
        self._depth_range: DepthRange | None = depth_range
        self.settings: CameraMonitorSettings = settings
        self._tracker: PerCamTrackerSettings = tracker
        self._color_settings: ColorSettings = colors
        self._fbo: Fbo = Fbo()
        self._tracklets: TrackletDraw = TrackletDraw(cam_id, board, self._tracklet_color)
        self._pose: PoseDraw = PoseDraw(cam_id, board, PoseDrawSettings(), colors, line_width=POSE_LINE_WIDTH)
        self._areas: PlayerAreasDraw = PlayerAreasDraw()
        self._depth_colormap: DepthColormap = DepthColormap()
        self._players: dict[int, Tracklet[None]] = {}           # the camera's, by device id
        self._colors: list[Color] = []                          # the players', by track id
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
        s: CameraMonitorSettings = self.settings
        stage: int = int(s.pose)
        self._tracklets.update()
        if stage != POSE_OFF:
            self._pose.stage = stage
            self._pose.update()
        tracklets: list[CameraTracklet] = self._tracklets.tracklets
        players: dict[int, Tracklet[None]] = self._board.get_tracklets()
        poses: FrameDict | None = self._board.get_frames(stage) if stage != POSE_OFF else None
        show: CameraMonitorView = CameraMonitorView(s.show)
        depth_range: DepthRange | None = self._depth_range
        near, far = (depth_range.near, depth_range.far) if depth_range is not None else (0.0, 0.0)
        gates: PlayerGates | None = player_gates(self._tracker) if s.areas else None
        colors: list[Color] = self._color_settings.track_colors
        drawn: tuple = (self._image.timestamp, show, s.colormap, near, far, s.tracklets, gates, stage,
                        tuple(color.to_tuple() for color in colors))
        if (drawn == self._drawn and tracklets is self._drawn_tracklets and players is self._drawn_players
                and poses is self._drawn_poses) or not self._fbo.allocated:
            return
        self._drawn = drawn
        self._drawn_tracklets = tracklets
        self._drawn_players = players
        self._drawn_poses = poses
        self._players = {player.device_id: player for player in players.values()
                         if player.cam_id == self._cam_id and not player.is_removed}
        self._colors = colors
        self._areas.gates = gates
        if self._image.texture.allocated:
            self._areas.aspect_ratio = self._image.texture.width / self._image.texture.height
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        self._fbo.begin()
        clear_color()
        if self._depth is None or show == CameraMonitorView.COLOR:
            if self._image.texture.allocated:
                self._image.texture.draw()
        else:
            self._depth_colormap.use(self._depth.texture, self._image.texture, near, far, DRAW_MODES[show], s.colormap)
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
        return tracklet_color(tracklet, self._players.get(tracklet.id), self._colors)
