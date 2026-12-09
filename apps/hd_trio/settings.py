"""HD Trio's settings tree, its root ``Settings``, which holds ``setup``; its files in ``apps/hd_trio/data/settings/``."""

from enum import IntEnum, auto
from typing import Any

from modules.settings import BaseSettings, Field, Group, GroupList, Kind, Pinned, Widget
from modules.panel import PanelSettings
from modules.camera import CameraHealthSettings, CameraResolution, CameraSettings, ImuSettings
from modules.camera.oakd import IrLightSettings, OakColorSensorSettings, OakDeviceSettings, OakReprojectionSettings, WarpSettings
from modules.recording import PlayerSettings, RecorderSettings
from modules import render
from modules.inout import OscSoundSettings, OscReceiverSettings
from modules.utils import Color
from modules.pose import nodes, pipeline, trackers, analytics
from modules.pose.window import WindowNodeSettings
from modules.perception import BoxPredictorSettings, CameraSyncSettings, PerceptionFrameJoinSettings, PerceptionHealthSettings, Runtime, \
    PersonDetectorSettings, PlayerSelectorSettings, PoseDetectorSettings, PersonSegmenterSettings
from modules.gl import BlendState, Colormap
from modules.flow.fluid_2d import DensitySettings
from modules.window import WindowManagerSettings, WindowSettings
from .artnet_bars import ArtNetBarsSettings


# ---------------------------------------------------------------------------
#  Pipeline stages, the sequencer's states & settings
# ---------------------------------------------------------------------------

class Stage(IntEnum):
    RAW =       0
    CLEAN =     auto()
    SMOOTH =    auto()
    LERP =      auto()


class HdTrioState(IntEnum):
    """The sequencer's states, in play order.

    The integer value is also the audio cue: it is sent verbatim on
    ``/global/state`` and the Max patch plays ``state{value}.wav``.
    Renumbering re-points every narration cue.
    """
    WELCOME_IN =    0
    WELCOME =       auto()
    MOVEMENT =      auto()
    WHITE_POSE =    auto()
    FLUID =         auto()
    PRACTICE =      auto()
    ENJOY_IN =      auto()
    ENJOY =         auto()
    PLAY =          auto()
    CONCLUSION =    auto()
    BLACKOUT =      auto()
    OUTRO =         auto()

# OUTRO is the sequencer's last cue: it ends on the playlist's last entry, so it stays last.
_HD_TRIO_STATES = list(HdTrioState)
_STATE_DURATIONS: dict[HdTrioState, float] = {
    HdTrioState.WELCOME_IN: 3.0,
    HdTrioState.WELCOME: 5.0,
    HdTrioState.MOVEMENT: 24.0,
    HdTrioState.WHITE_POSE: 3.0,
    HdTrioState.FLUID: 3.0,
    HdTrioState.PRACTICE: 10.0,
    HdTrioState.ENJOY_IN: 3.0,
    HdTrioState.ENJOY: 10.0,
    HdTrioState.PLAY: 170.0,
    HdTrioState.CONCLUSION: 6.0,
    HdTrioState.BLACKOUT: 12.0,
    HdTrioState.OUTRO: 6.0,
}


class HdTrioSequencerSettings(BaseSettings):
    """The sequencer's playlist: which states, how long each, and its skip; the session starts and ends it."""
    states:         Field[list[HdTrioState]] = Field(_HD_TRIO_STATES, widget=Widget.checklist, description="States to play")
    # Indexed by HdTrioState value, not by playlist position — must cover every member.
    durations:      Field[list]        = Field([_STATE_DURATIONS[s] for s in HdTrioState], min=0.0, max=600.0, step=0.1, description="State durations (s)")
    state:          Field[HdTrioState]   = Field(HdTrioState.OUTRO, access=Field.DISPLAY, description="Current state", block=True)
    state_progress: Field[float]       = Field(0.0, min=0.0, max=1.0, widget=Widget.slider, access=Field.DISPLAY, description="State progress")
    progress:       Field[float]       = Field(0.0, min=0.0, max=1.0, widget=Widget.slider, access=Field.DISPLAY, description="Overall progress")
    skip:           Field[bool]        = Field(False, widget=Widget.button, description="Skip to next state", block=True)
    loop:           Field[bool]        = Field(False, description="Loop the playlist back to its start")


# ---------------------------------------------------------------------------
#  Oak camera group (3 cameras)
# ---------------------------------------------------------------------------

class HdTrioCameraSettings(CameraSettings):
    """One of hd_trio's color OAK-Ds: its status, its device, its IMU, its color sensor, its IR lights, its
    reprojection and its device warp's calibration."""
    device: Group[OakDeviceSettings] = Group(OakDeviceSettings, description="The OAK-D to open, its link, load and temperature")
    imu:          Group[ImuSettings]            = Group(ImuSettings, description="The camera's IMU: its mount")
    sensor:       Group[OakColorSensorSettings] = Group(OakColorSensorSettings, description="The color sensor's exposure, white balance and image")
    ir_lights:    Group[IrLightSettings]        = Group(IrLightSettings, description="The device's IR lights")
    reprojection: Group[OakReprojectionSettings] = Group(OakReprojectionSettings, description="How the frame is straightened")
    warp:         Group[WarpSettings]           = Group(WarpSettings, description="The warp's calibration, from the IMU at Straighten")


class OakGroup(BaseSettings):
    requested_fps     : Field[float]           = Field(30.0, min=1.0, max=120.0, access=Field.INIT, description="Rate asked of every camera (/s)")
    resolution        : Field[CameraResolution] = Field(CameraResolution.P1080, access=Field.INIT, description="Sensor mode. P720 and P800 on both sensors, P1080 color only.")
    sim_enabled: Field[bool]            = Field(False, access=Field.INIT, description="Enable simulation mode")
    replay            : Field[bool]            = Field(False, access=Field.INIT, description="Play on the host without an OAK device")

    straighten        : Field[bool]            = Field(False, widget=Widget.button, description="Straighten every camera: each warp rebuilt from its IMU reading (reopens them)")

    _cam_share: list = [requested_fps, resolution.as_('sensor.resolution')]

    camera_health: Group[CameraHealthSettings]      = Group(CameraHealthSettings, description="Whether the cameras run as set")
    cam_0        : Group[HdTrioCameraSettings]         = Group(HdTrioCameraSettings, share=_cam_share, description="Camera 0")
    cam_1        : Group[HdTrioCameraSettings]         = Group(HdTrioCameraSettings, share=_cam_share, description="Camera 1")
    cam_2        : Group[HdTrioCameraSettings]         = Group(HdTrioCameraSettings, share=_cam_share, description="Camera 2")
    simulator    : Group[PlayerSettings]         = Group(PlayerSettings, share=[requested_fps.as_('fps')], description="-sim: the recording played in the cameras' place")
    frame_sync   : Group[CameraSyncSettings]      = Group(CameraSyncSettings, share=[requested_fps.as_('fps')], description="The cameras' frames joined by capture time")

    @property
    def cameras(self) -> list[HdTrioCameraSettings]:
        return [self.cam_0, self.cam_1, self.cam_2]


# ---------------------------------------------------------------------------
#  InOut group (OSC + 3 ArtNet controllers)
# ---------------------------------------------------------------------------

class _OscSoundSettings(OscSoundSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="The pose stage sent to the sound")


class InOutGroup(BaseSettings):
    osc_sound:        Group[_OscSoundSettings]   = Group(_OscSoundSettings, description="The OSC to the sound in Max")
    artnet_0 :        Group[ArtNetBarsSettings]  = Group(ArtNetBarsSettings, description="Player 0's Art-Net bars")
    artnet_1 :        Group[ArtNetBarsSettings]  = Group(ArtNetBarsSettings, description="Player 1's Art-Net bars")
    artnet_2 :        Group[ArtNetBarsSettings]  = Group(ArtNetBarsSettings, description="Player 2's Art-Net bars")

    @property
    def artnets(self) -> list[ArtNetBarsSettings]:
        return [self.artnet_0, self.artnet_1, self.artnet_2]


# ---------------------------------------------------------------------------
#  Pose stages (pose/pipeline.py), each its steps' settings in the order they run, then its window
# ---------------------------------------------------------------------------

class RawStageSettings(BaseSettings):
    """The raw stage: the poses as perception hands them."""
    window            : Group[WindowNodeSettings]                = Group(WindowNodeSettings, description="The raw poses' window of frames")


class CleanStageSettings(BaseSettings):
    """The clean stage: the points' confidence filter, then the angles' velocities between frames."""
    confidence_filter : Group[nodes.DualConfidenceFilterSettings]   = Group(nodes.DualConfidenceFilterSettings, description="Drops the points whose score is too low")
    velocity_extractor: Group[nodes.AngleVelocityExtractorSettings] = Group(nodes.AngleVelocityExtractorSettings, description="The angles' velocities between frames")
    window            : Group[WindowNodeSettings]                   = Group(WindowNodeSettings, description="The clean poses' window of frames")


class SmoothStageSettings(BaseSettings):
    """The smooth stage: the points' estimator, the motion and its moving average over the frames, then the group's
    window correlation and its result's sticky filler."""
    point_estimator     : Group[nodes.PointEstimatorSettings]         = Group(nodes.PointEstimatorSettings, description="Smooths the points")
    motion_extractor    : Group[nodes.AngleMotionExtractorSettings]   = Group(nodes.AngleMotionExtractorSettings, description="The motion from the angles' speeds")
    moving_average      : Group[nodes.MovingAverageSmootherSettings]  = Group(nodes.MovingAverageSmootherSettings, description="The motion's moving average")
    window_correlation  : Group[analytics.WindowCorrelationSettings]  = Group(analytics.WindowCorrelationSettings, description="The players' similarity over the window")
    similarity_sticky   : Group[nodes.SimilarityStickyFillerSettings] = Group(nodes.SimilarityStickyFillerSettings, description="Holds a pair's similarity across a frame without one")
    window              : Group[WindowNodeSettings]                   = Group(WindowNodeSettings, description="The smooth poses' window of frames, which the correlation reads")


class LerpStageSettings(BaseSettings):
    """The lerp stage, on the tick: the points' interpolator, then the motion's and the similarity's spring followers;
    its motion extractor is the smooth stage's."""
    interpolator       : Group[nodes.DeadReckoningInterpolatorSettings] = Group(nodes.DeadReckoningInterpolatorSettings, description="Carries the points to the tick's time")
    spring_follower    : Group[nodes.SpringFollowerSettings]            = Group(nodes.SpringFollowerSettings, description="Eases the motion to the tick")
    similarity_follower: Group[nodes.SpringFollowerSettings]            = Group(nodes.SpringFollowerSettings, description="Eases the similarity to the tick")
    window             : Group[WindowNodeSettings]                      = Group(WindowNodeSettings, description="The lerp poses' window of frames")


# ---------------------------------------------------------------------------
#  Perception group
# ---------------------------------------------------------------------------

class PerceptionSource(IntEnum):
    """Where -sim's perception comes from."""
    PIPELINE =  0       # the PC's perception runs on the recording's video, as live
    RECORDING = 1       # the recording's tracklets, poses and masks; no model runs


class PerceptionGroup(BaseSettings):
    """The perception on the PC, in the order it runs: where -sim takes it from and what its models run on, the person detector, the player selector, the players' boxes, the pose model and the mask, each model with
    its run, then the perception frame join and the perception's light."""
    source       : Field[PerceptionSource] = Field(PerceptionSource.PIPELINE, access=Field.INIT, description="In -sim, run the perception or play the recording's")
    runtime      : Field[Runtime] = Field(Runtime.TRT, access=Field.INIT, description="Runtime the models run on")
    onnx_path       : Field[str]       = Field("data/models", access=Field.INIT, visible=False)
    engine_path     : Field[str]       = Field("data/models", access=Field.INIT, visible=False)
    verbose         : Field[bool]      = Field(False, access=Field.INIT, description="Report each model's times")

    _model_share: list = [runtime.as_('runner.runtime'), onnx_path.as_('runner.onnx_path'), engine_path.as_('runner.engine_path'),
                          verbose.as_('runner.verbose')]

    perception_health      : Group[PerceptionHealthSettings] = Group(PerceptionHealthSettings, description="Whether perception keeps up with the cameras")
    person_detector        : Group[PersonDetectorSettings]  = Group(PersonDetectorSettings, share=_model_share, description="The PC's person detector")
    player_selector        : Group[PlayerSelectorSettings]  = Group(PlayerSelectorSettings, description="The PC's player selector")
    box_predictor          : Group[BoxPredictorSettings]    = Group(BoxPredictorSettings, description="The players' boxes: their age and prediction")
    pose_detector          : Group[PoseDetectorSettings]    = Group(PoseDetectorSettings, share=_model_share, defaults={"runner.interval": 2}, description="The PC's pose model")
    person_segmenter       : Group[PersonSegmenterSettings] = Group(PersonSegmenterSettings, share=_model_share, description="The mask")
    perception_frame_join  : Group[PerceptionFrameJoinSettings] = Group(PerceptionFrameJoinSettings, description="The perception frames' rate and latency")


# ---------------------------------------------------------------------------
#  Pose pipeline group
# ---------------------------------------------------------------------------

class PoseGroup(BaseSettings):
    """The processing after the raw pose, by stage in the order they run."""
    pose_pipeline  : Group[pipeline.PosePipelineSettings]    = Group(pipeline.PosePipelineSettings, description="The pose pipeline's rate and latency")
    raw            : Group[RawStageSettings]                 = Group(RawStageSettings, description="The poses as perception hands them")
    clean          : Group[CleanStageSettings]               = Group(CleanStageSettings, description="The points filtered, the angles' velocities")
    smooth         : Group[SmoothStageSettings]              = Group(SmoothStageSettings, description="The points smoothed, the motion and the similarity")
    lerp           : Group[LerpStageSettings]                = Group(LerpStageSettings, description="The poses carried to the render's tick")


# ---------------------------------------------------------------------------
#  Session group (recording lifecycle: OSC and the recorder)
# ---------------------------------------------------------------------------

class SessionGroup(BaseSettings):
    """The session, one run of the sequencer, recorded or not, and its recorders."""
    start:         Field[bool]  = Field(False, widget=Widget.button, description="Start the session", pinned=Pinned.MAIN)
    stop:          Field[bool]  = Field(False, widget=Widget.button, description="Stop the session")
    recording:     Field[bool]  = Field(False, access=Field.DISPLAY, description="Whether the video recorder records")
    name:          Field[str]   = Field("", widget=Widget.input, description="Recording group ID")
    record:        Field[bool]  = Field(True, description="Record the session")

    osc:        Group[OscReceiverSettings]     = Group(OscReceiverSettings, description="The OSC coming in: start and stop the recording, its group's name")
    video:      Group[RecorderSettings] = Group(RecorderSettings, share=[recording], description="Records the cameras' frames, tracklets, poses and masks in chunks")


# ---------------------------------------------------------------------------
#  Flow and render settings (the flow chain; the center, the final picture, the monitors, the colors, the windows)
# ---------------------------------------------------------------------------

# Stage-aware subclasses — override Field[int] with Field[Stage] for dropdown UI
class _DataLayerSettings(render.DataLayerSettings):
    stage: Field[Stage] = Field(Stage.SMOOTH, description="The pose stage drawn")

class _MotionTimeDrawSettings(render.MotionTimeDrawSettings):
    stage: Field[Stage] = Field(Stage.RAW, description="Pipeline stage for pose data")

class PerceptionMonitorPose(IntEnum):
    """The pose stage the perception monitor draws, or off."""
    OFF =       render.POSE_OFF
    RAW =       Stage.RAW
    CLEAN =     Stage.CLEAN
    SMOOTH =    Stage.SMOOTH
    LERP =      Stage.LERP

class _PerceptionMonitorSettings(render.PerceptionMonitorSettings):
    """The perception monitor, without a depth: it shows the color."""
    view:     Field[render.PerceptionMonitorView] = Field(render.PerceptionMonitorView.COLOR, visible=False, saved=False)
    colormap: Field[Colormap] = Field(Colormap.JET, visible=False, saved=False)
    pose:     Field[PerceptionMonitorPose] = Field(PerceptionMonitorPose.RAW, description="The pose stage drawn, or off")

class HdTrioPoseMonitorLineSettings(render.PoseMonitorLineSettings):
    """The pose monitor's lines, in their own color or their player's."""
    player_color: Field[bool] = Field(False, description="The lines in their player's color (the flow's color card)")


class _PoseMonitorSettings(render.PoseMonitorSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="The pose stage drawn")
    lines: Group[HdTrioPoseMonitorLineSettings] = Group(HdTrioPoseMonitorLineSettings, description="The pose's lines")
    data:  Group[_DataLayerSettings] = Group(_DataLayerSettings, share=[stage], description="The features over the pose")

class SnapPoint(IntEnum):
    """Body landmark that stays pinned in the output frame."""
    SHOULDERS = 0
    HIPS      = 1
    FEET      = 2


class ViewWindowSettings(BaseSettings):
    """ViewWindow, the window the view cuts from the camera image: the player's pose pinned, sized and turned in it,
    or a fixed window."""
    target_x:           Field[float] = Field(0.5, min=0.0, max=1.0, description="Horizontal position of the pinned point in the output")
    target_y:           Field[float] = Field(0.33, min=0.0, max=1.0, description="Vertical position of the pinned point in the output")
    target_size:        Field[float] = Field(0.27, min=0.01, max=1.0, description="Torso height as a fraction of output height (zoom)")
    dst_aspectratio:    Field[float] = Field(0.5625, min=0.5, max=2.0, description="Output aspect ratio (9/16 = 0.5625)")
    torso_upright:      Field[bool] = Field(True, description="Straighten the torso to vertical; off, it tilts with the body", block=True)
    snap_point:         Field[SnapPoint] = Field(SnapPoint.SHOULDERS, description="Body point pinned in the frame; scale and rotation from the torso")
    follow_pose:        Field[bool] = Field(True, description="The view follows the pose; off, it is a fixed window of the camera image", block=True)
    fixed_x:            Field[float] = Field(0.5, min=0.0, max=1.0, description="Fixed window's center across the camera image")
    fixed_y:            Field[float] = Field(0.5, min=0.0, max=1.0, description="Fixed window's center down the camera image")
    fixed_height:       Field[float] = Field(1.0, min=0.05, max=2.0, description="Fixed window's height, as a fraction of the camera image's")


class ViewLayerSettings(render.StageLayerSettings):
    """The view's size; its window in its panel."""
    width:  Field[int] = Field(1080, min=32, max=4096, step=8, description="The view's width (pixels)")
    height: Field[int] = Field(1920, min=32, max=4096, step=8, description="The view's height (pixels)")
    window: Group[ViewWindowSettings] = Group(ViewWindowSettings, description="The view's window on the camera image, on the player's pose or fixed")


class ForegroundSettings(BaseSettings):
    """Foreground, the player's image on the view: graded, cut in bands, colorized toward the player's color."""
    enabled:        Field[bool]  = Field(True, description="Colorize on; off, the foreground as it is")
    blend_factor:   Field[float] = Field(0.2, min=0.0, max=1.0, description="Foreground temporal blending")
    exposure:       Field[float] = Field(1.2, min=0.1, max=3.0, description="Exposure multiplier")
    gamma:          Field[float] = Field(1.0, min=0.5, max=2.0, description="Gamma correction")
    offset:         Field[float] = Field(0.0, min=-0.5, max=0.5, description="Exposure offset")
    contrast:       Field[float] = Field(1.1, min=0.5, max=2.0, description="Contrast")
    saturation:     Field[float] = Field(2.0, min=0.5, max=2.0, description="Color saturation")
    # Cel shade
    levels:         Field[int]   = Field(9, min=0, max=12, description="Number of color bands (0 = off: no bands)")
    smoothness:     Field[float] = Field(0.33, min=0.0, max=0.5, description="Gradient between bands")
    # Colorize
    colorize:       Field[float] = Field(0.96, min=0.0, max=1.0, description="Colorize toward the player's color (0.0 = off)")
    # Post
    sharpen:        Field[float] = Field(0.0, min=0.0, max=2.0, description="Sharpen result (0.0 = off)")
    use_mask:       Field[bool]  = Field(True, description="Apply mask to foreground")


class PlayerColorsSettings(BaseSettings):
    """The players' colors, one per camera."""
    player_0: Field[Color] = Field(Color(1.0, 0.0, 0.0), description="Camera 0's player's color")
    player_1: Field[Color] = Field(Color(0.0, 0.0, 1.0), description="Camera 1's player's color")
    player_2: Field[Color] = Field(Color(0.0, 1.0, 0.0), description="Camera 2's player's color")

    @property
    def player_colors(self) -> list[Color]:
        """The players' colors, in camera order."""
        return [self.player_0, self.player_1, self.player_2]


class PlayerColorLayerSettings(render.StageLayerSettings):
    """The color stage: the reset, the players' colors and the foreground's grade."""
    players:    Group[PlayerColorsSettings] = Group(PlayerColorsSettings, description="The players' colors, one per camera")
    foreground: Group[ForegroundSettings]   = Group(ForegroundSettings, description="The player's image graded and colorized toward the player's color")


class FigureLayerSettings(BaseSettings):
    """A figure: a pose's lines on the view."""
    line_width:     Field[float] = Field(3.0, min=0.5, max=10.0, description="Line thickness (pixels)")
    line_smooth:    Field[float] = Field(0.0, min=0.0, max=5.0, description="Line anti-aliasing radius (pixels)")
    use_scores:     Field[bool]  = Field(False, description="Fade the lines by the points' scores")
    draw_anchors:   Field[bool]  = Field(False, description="Show the shoulders', hips' and ankles' midpoints as circles")


class SimilarityLayerSettings(BaseSettings):
    """The similarity: each camera's mask in its player's color by how alike the players move, over the own mask
    mixed with the foreground."""
    blend_mode:             Field[BlendState.BlendMode] = Field(BlendState.BlendMode.ALPHA, description="How the mask is drawn over the layers before it")
    similarity_threshold:   Field[float] = Field(0.1, min=0.0, max=1.0, description="Similarity below this contributes nothing")
    similarity_exponent:    Field[float] = Field(1.0, min=0.0, max=5.0, description="Exponent on the similarity over its threshold")
    foreground_threshold:   Field[float] = Field(0.2, min=0.0, max=0.95, description="The players' lowest similarity below which the foreground does not show")
    layered:                Field[float] = Field(0.8, min=0.0, max=1.0, description="0 = additive, 1 = own in front")


class IntroSettings(BaseSettings):
    """The intro figure: one camera's player in a recording, played as a figure on every screen in the intro states."""
    player: Group[PlayerSettings]                   = Group(PlayerSettings, defaults={"video_path": "intro"}, description="The intro recording, its in and out markers")
    cam_id: Field[int]                              = Field(0, min=0, max=7, access=Field.INIT, description="The camera whose player is the figure")
    color:  Field[Color]                            = Field(Color(1.0, 1.0, 1.0), description="The figure's color")
    pose:   Group[FigureLayerSettings]              = Group(FigureLayerSettings, description="The figure's lines")


class SequencerGroup(BaseSettings):
    """The sequencer: its playlist of states, the intro figure that plays in it and the session that records a run."""
    input_fps: Field[float] = Field(30.0, access=Field.INIT, visible=False, description="The cameras' rate (fps), shared from the root")
    states:  Group[HdTrioSequencerSettings] = Group(HdTrioSequencerSettings, description="The states, their durations and the one playing")
    intro:   Group[IntroSettings]           = Group(IntroSettings, description="The intro figure: its recording, camera and lines")
    session: Group[SessionGroup]            = Group(SessionGroup, share=[input_fps.as_('video.fps')], description="The session the sequencer runs, and its recording")


class HdTrioWindowManagerSettings(WindowManagerSettings):
    """The render's windows: window 0 the operator's, windows 1-3 the cameras'"""
    latency: Field[float] = Field(float('nan'), access=Field.DISPLAY, pinned=Pinned.MAIN, label="Segmentations", description="Capture of an image to the swap that first shows it with its mask, average (ms)")
    operator_background: Field[Color] = Field(Color(0.0, 0.0, 0.0), widget=Widget.color, description="The color behind the monitors in the operator window")
    window_0: Group[WindowSettings]        = Group(WindowSettings, description="Window 0: the operator's viewports")
    window_1: Group[WindowSettings]        = Group(WindowSettings, description="Window 1: camera 0's output")
    window_2: Group[WindowSettings]        = Group(WindowSettings, description="Window 2: camera 1's output")
    window_3: Group[WindowSettings]        = Group(WindowSettings, description="Window 3: camera 2's output")


class Monitor(IntEnum):
    """The kinds of monitor a viewport can hold, in the chain's order: the perception's with the cameras' readings,
    each flow stage's, the final picture, the timings, and the pose's with the motion time."""
    PERCEPTION =        0
    CAMERA_READINGS =   auto()
    VIEW =              auto()
    COLOR =             auto()
    FIGURE =            auto()
    SIMILARITY =   auto()
    MOTION =            auto()
    BRIDGE =            auto()
    FLUID =             auto()
    FINAL =             auto()
    TIME_SERIES =       auto()
    POSE =              auto()
    MOTION_TIME =       auto()


# Each kind's settings and its starting values: a flow monitor shows its stage's main output; the readings and the
# final picture are the chain's own layers and have none
MONITORS: dict[Monitor, Kind] = {
    Monitor.PERCEPTION:      Kind(_PerceptionMonitorSettings),
    Monitor.CAMERA_READINGS: Kind(render.EmptyLayerSettings),
    Monitor.VIEW:            Kind(render.Monitor2DLayerSettings, {'texture': 'output.image'}),
    Monitor.COLOR:           Kind(render.Monitor2DLayerSettings, {'texture': 'output.color'}),
    Monitor.FIGURE:          Kind(render.Monitor2DLayerSettings, {'texture': 'player'}),
    Monitor.SIMILARITY: Kind(render.Monitor2DLayerSettings, {'texture': 'output'}),
    Monitor.MOTION:          Kind(render.Monitor2DLayerSettings, {'texture': 'output.velocity'}),
    Monitor.BRIDGE:          Kind(render.Monitor2DLayerSettings, {'texture': 'output.density'}),
    Monitor.FLUID:           Kind(render.Monitor2DLayerSettings, {'texture': 'output.density'}),
    Monitor.FINAL:           Kind(render.EmptyLayerSettings),
    Monitor.TIME_SERIES:     Kind(render.TimeSeriesLayerSettings),
    Monitor.POSE:            Kind(_PoseMonitorSettings),
    Monitor.MOTION_TIME:     Kind(_MotionTimeDrawSettings),
}


class ViewportSettings(render.ViewportSettings):
    """A viewport: whether it is on in the operator's window, and its monitors, the bottom layer first, each with its
    own settings."""
    layers = GroupList(MONITORS, switch='enabled', description="The viewport's monitors, the bottom layer first")


class ViewportsSettings(render.ViewportsSettings):
    """The viewports in the operator's window, each on or off and a row of the cameras with its monitors, the bottom
    layer first; viewport 0 is the output, which windows 1-3 show, a camera each. Part of the render, with presets of
    its own."""
    viewport_0: Group[ViewportSettings] = Group(ViewportSettings, defaults={'layers': [Monitor.FINAL]}, description="Viewport 0's monitors")
    viewport_1: Group[ViewportSettings] = Group(ViewportSettings, defaults={'layers': [Monitor.PERCEPTION, Monitor.CAMERA_READINGS]}, description="Viewport 1's monitors")
    viewport_2: Group[ViewportSettings] = Group(ViewportSettings, description="Viewport 2's monitors")
    viewport_3: Group[ViewportSettings] = Group(ViewportSettings, description="Viewport 3's monitors")


class RenderSettings(BaseSettings):
    """The render: the stage, the freeze, the viewports and the windows."""
    stage:       Field[Stage] = Field(Stage.LERP, description="The pose stage the fluid, the similarity and the states read")
    freeze_frame: Field[bool] = Field(False, description="Hold the last frame and all the monitors show; a changed setting shows on it")
    viewports: Group[ViewportsSettings] = Group(ViewportsSettings, presets=True, description="The viewports in the operator's window, each a list of its monitors, the bottom layer first")
    window : Group[HdTrioWindowManagerSettings] = Group(HdTrioWindowManagerSettings, description="The windows: the operator's and each camera's output")


class _DensitySettings(DensitySettings):
    """The density, its fade the motion's (`MotionFadeFluid2DLayerSettings`)."""
    fade_time: Field[float] = Field(0.0, visible=False, saved=False)


class MotionFadeFluid2DLayerSettings(render.Fluid2DLayerSettings):
    """Each screen's fluid, its density fading faster the more its player moves: from `fade_time_still` at rest to
    `fade_time_moving` at full motion, along the motion squared (`RenderSettings.stage`'s `AngleMotion`, 0 to 1)."""
    density: Group[_DensitySettings] = Group(_DensitySettings, description="The density: its color, weight and fade")
    fade_time_still:  Field[float] = Field(18.0, min=0.0, max=300.0, step=1.0, block=True, description="Seconds the density takes to fade to 1% while the player stands still")
    fade_time_moving: Field[float] = Field(4.0, min=0.0, max=300.0, step=1.0, description="Seconds at full motion; between the two along the motion squared")
    fade_time_used:   Field[list[float]] = Field([0.0, 0.0, 0.0], access=Field.DISPLAY, description="Each screen's fade now (s)")


class FlowSettings(BaseSettings):
    """The flow chain, in its order: the view, the color, the figure, the similarity, the motion, the bridge and the
    fluid; the LUT the final picture is drawn through."""
    view   : Group[ViewLayerSettings]            = Group(ViewLayerSettings, description="The camera image and the mask, centered on the player's pose")
    color  : Group[PlayerColorLayerSettings]     = Group(PlayerColorLayerSettings, description="The players' colors and what is made from them: the density's color, the mask and the foreground")
    figure : Group[FigureLayerSettings]          = Group(FigureLayerSettings, description="The player's pose on the view, as lines")
    similarity: Group[SimilarityLayerSettings] = Group(SimilarityLayerSettings, description="The players' masks by how alike they move, the own one mixed with its foreground")
    motion : Group[render.Motion2DLayerSettings] = Group(render.Motion2DLayerSettings, description="The optical flow on the view's image")
    bridge : Group[render.Bridge2DLayerSettings] = Group(render.Bridge2DLayerSettings, description="The motion turned into the fluid's velocity and density")
    fluid  : Group[MotionFadeFluid2DLayerSettings] = Group(MotionFadeFluid2DLayerSettings, description="The fluid, its density fading by the player's motion")
    lut    : Group[render.LutSettings]           = Group(render.LutSettings, description="The LUT the final picture, the fluid and the similarity, is drawn through")


# ---------------------------------------------------------------------------
#  Root settings
# ---------------------------------------------------------------------------


class SetupSettings(BaseSettings):
    """The machine and the site, in the data's order: the cameras, the perception, the pose, the flow,
    the sequencer with the session that records it, the render with its windows, the panel and, last, what goes out to
    the sound and the lights."""
    max_players: Field[int]   = Field(3, access=Field.INIT, description="Number of players")
    num_cams   : Field[int]   = Field(3, access=Field.INIT, description="Number of cameras")
    input_fps  : Field[float] = Field(30.0, min=1.0, max=120.0, access=Field.INIT, description="The cameras' rate (fps)")

    camera : Group[OakGroup]     = Group(OakGroup, share=[input_fps.as_('requested_fps')], description="The OAK-D cameras")
    perception: Group[PerceptionGroup] = Group(PerceptionGroup, description="The perception on the PC")
    pose   : Group[PoseGroup]    = Group(PoseGroup, share=[input_fps.as_('lerp.interpolator.input_frequency'),
                                                     input_fps.as_('smooth.window_correlation.input_frequency')], description="The pose stages after the raw pose")
    flow   : Group[FlowSettings]    = Group(FlowSettings, share=[input_fps.as_('motion.fps')], presets=True, description="The flow chain, with presets of its own")
    render: Group[RenderSettings]  = Group(RenderSettings, description="The render: its pose stage, the viewports and the windows")
    sequencer: Group[SequencerGroup] = Group(SequencerGroup, share=[input_fps], description="The sequencer, the intro figure and the session")
    panel : Group[PanelSettings] = Group(PanelSettings, description="This panel")
    inout  : Group[InOutGroup]   = Group(InOutGroup, description="The OSC to the sound and the Art-Net bars")


class Settings(BaseSettings):
    setup: Group[SetupSettings] = Group(SetupSettings, description="The machine and the site")
