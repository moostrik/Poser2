"""The camera's monitor, what the camera delivered: the inference frame's color, its depth in a colormap, or the depth over
the color, and over them the tracker's boxes and areas and the raw pose's points."""

from OpenGL.GL import GL_RGBA16F

from modules import render
from modules.camera import CameraTracklet
from modules.gl import Fbo, BlendState, Texture, clear_color
from modules.pose import FrameDict
from modules.tracker import PerCamTrackerSettings, PlayerGates, player_gates
from ....board import RenderBoard
from ....settings import CameraMonitorSettings, CameraMonitorView, Stage, ViewCropSettings

POSE_LINE_WIDTH: float = 2.0        # pixels
DRAW_MODES: dict[CameraMonitorView, render.DepthDrawMode] = {CameraMonitorView.DEPTH: render.DepthDrawMode.COLOR,
                                                       CameraMonitorView.BOTH: render.DepthDrawMode.OVER_IMAGE}


class CameraMonitorLayer(render.LayerBase):
    """The inference frame's `image` and `depth` as `settings.show` says, the depth on a log scale from the view's `near` to
    its `far` (`band`, the view's crop, its front and back), and over them, as `settings.areas` says, camera `cam_id`'s
    boxes, the areas of the `tracker`'s settings and the raw pose's points; drawn again with each new frame, with new
    tracklets and new poses."""

    def __init__(self, cam_id: int, board: RenderBoard, image: render.InferenceFrameImageLayer, depth: render.InferenceFrameDepthLayer,
                 settings: CameraMonitorSettings, band: ViewCropSettings, tracker: PerCamTrackerSettings) -> None:
        self._board: RenderBoard = board
        self._image: render.InferenceFrameImageLayer = image
        self._depth: render.InferenceFrameDepthLayer = depth
        self.settings: CameraMonitorSettings = settings
        self._band: ViewCropSettings = band
        self._tracker: PerCamTrackerSettings = tracker
        self._fbo: Fbo = Fbo()
        self._tracklets: render.TrackletDraw = render.TrackletDraw(cam_id, board)
        self._pose: render.PoseDraw = render.PoseDraw(cam_id, board, render.PoseDrawSettings(), stage=Stage.RAW, line_width=POSE_LINE_WIDTH)
        self._areas: render.PlayerAreasDraw = render.PlayerAreasDraw()
        self._depth_colormap: render.DepthColormap = render.DepthColormap()
        self._drawn: tuple | None = None
        self._drawn_tracklets: list[CameraTracklet] | None = None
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
        self._tracklets.update()
        self._pose.update()
        tracklets: list[CameraTracklet] = self._tracklets.tracklets
        poses: FrameDict = self._board.get_frames(Stage.RAW)
        s: CameraMonitorSettings = self.settings
        show: CameraMonitorView = CameraMonitorView(s.show)
        near, far = self._band.near, self._band.far
        gates: PlayerGates | None = player_gates(self._tracker) if s.areas else None
        drawn: tuple = (self._image.timestamp, show, s.colormap, near, far, gates)
        if (drawn == self._drawn and tracklets is self._drawn_tracklets and poses is self._drawn_poses) or not self._fbo.allocated:
            return
        self._drawn = drawn
        self._drawn_tracklets = tracklets
        self._drawn_poses = poses
        self._areas.gates = gates
        if self._image.texture.allocated:
            self._areas.aspect_ratio = self._image.texture.width / self._image.texture.height
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        self._fbo.begin()
        clear_color()
        if show == CameraMonitorView.COLOR:
            if self._image.texture.allocated:
                self._image.texture.draw()
        else:
            self._depth_colormap.use(self._depth.texture, self._image.texture, near, far, DRAW_MODES[show], s.colormap)
        if s.areas:
            BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
            self._tracklets.draw()
        self._areas.draw()
        if s.areas:
            BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
            self._pose.draw()
        self._fbo.end()
        BlendState.pop()
