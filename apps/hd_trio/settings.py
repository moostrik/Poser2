"""HD Trio's settings tree, its root ``Settings``, which holds ``setup``; its files in ``apps/hd_trio/data/settings/setup/``."""

from enum import IntEnum, auto
from typing import Any

from modules.settings import BaseSettings, Field, Group, Pinned, Widget
from modules.panel import PanelSettings
from modules.camera import CameraHealthSettings, CameraResolution, CameraSettings, ImuSettings
from modules.camera.oakd import IrLightSettings, OakColorSensorSettings, OakDeviceSettings, OakReprojectionSettings, WarpSettings
from modules.recording import ChunkSettings, PlayerSettings, RecorderSettings
from modules import render
from modules.inout import OscSoundSettings, OscReceiverSettings
from modules.utils import Color
from modules.tracker import PerCamTrackerSettings
from modules.pose import nodes, pipeline, trackers, window, analytics, PoseRecorderSettings
from modules.perception import BoxPredictorSettings, CameraSyncSettings, PerceptionFrameJoinSettings, Runtime, \
    PersonDetectorSettings, PoseDetectorSettings, PersonSegmenterSettings
from modules.gl import Colormap
from modules.window import WindowManagerSettings, WindowSettings
from .artnet_bars import ArtNetBarsSettings


# ---------------------------------------------------------------------------
#  Pipeline stages, show states & sequencer settings
# ---------------------------------------------------------------------------

class Stage(IntEnum):
    RAW =       0
    CLEAN =     auto()
    SMOOTH =    auto()
    PREDICT =   auto()
    LERP =      auto()


class ShowState(IntEnum):
    """Show states, in play order.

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

# OUTRO is the show's last cue: the show ends on the playlist's last entry, so it stays last.
_SHOW_STATES = list(ShowState)
_STATE_DURATIONS: dict[ShowState, float] = {
    ShowState.WELCOME_IN: 3.0,
    ShowState.WELCOME: 5.0,
    ShowState.MOVEMENT: 24.0,
    ShowState.WHITE_POSE: 3.0,
    ShowState.FLUID: 3.0,
    ShowState.PRACTICE: 10.0,
    ShowState.ENJOY_IN: 3.0,
    ShowState.ENJOY: 10.0,
    ShowState.PLAY: 170.0,
    ShowState.CONCLUSION: 6.0,
    ShowState.BLACKOUT: 12.0,
    ShowState.OUTRO: 6.0,
}


class ShowSequencerSettings(BaseSettings):
    """The show's playlist: which states, how long each, and the panel's controls."""
    states:         Field[list[ShowState]] = Field(_SHOW_STATES, widget=Widget.checklist, description="States to play")
    # Indexed by ShowState value, not by playlist position — must cover every member.
    durations:      Field[list]        = Field([_STATE_DURATIONS[s] for s in ShowState], min=0.0, max=600.0, step=0.1, description="State durations (s)")
    state:          Field[ShowState]   = Field(ShowState.OUTRO, access=Field.DISPLAY, description="Current state", block=True)
    state_progress: Field[float]       = Field(0.0, min=0.0, max=1.0, widget=Widget.slider, access=Field.DISPLAY, description="State progress")
    progress:       Field[float]       = Field(0.0, min=0.0, max=1.0, widget=Widget.slider, access=Field.DISPLAY, description="Overall progress")
    start:          Field[bool]        = Field(False, widget=Widget.button, description="Start show", block=True)
    stop:           Field[bool]        = Field(False, widget=Widget.button, description="Stop show")
    skip:           Field[bool]        = Field(False, widget=Widget.button, description="Skip to next state")
    loop:           Field[bool]        = Field(False, description="Loop show back to start")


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
    warp:         Group[WarpSettings]           = Group(WarpSettings)


class OakGroup(BaseSettings):
    num_cams       : Field[int]            = Field(1, access=Field.INIT, visible=False, description="Number of cameras")
    requested_fps     : Field[float]           = Field(30.0, min=1.0, max=120.0, access=Field.INIT, description="Rate asked of every camera (/s)")
    resolution        : Field[CameraResolution] = Field(CameraResolution.P1080, access=Field.INIT, description="Sensor mode. P720 and P800 on both sensors, P1080 color only.")
    sim_enabled: Field[bool]            = Field(False, access=Field.INIT, description="Enable simulation mode")
    replay            : Field[bool]            = Field(False, access=Field.INIT, description="Play on the host without an OAK device")

    straighten        : Field[bool]            = Field(False, widget=Widget.button, description="Straighten every camera: each warp rebuilt from its IMU reading (reopens them)")

    _cam_share: list = [requested_fps, resolution.as_('sensor.resolution')]

    cam_0        : Group[HdTrioCameraSettings]         = Group(HdTrioCameraSettings, share=_cam_share)
    cam_1        : Group[HdTrioCameraSettings]         = Group(HdTrioCameraSettings, share=_cam_share)
    cam_2        : Group[HdTrioCameraSettings]         = Group(HdTrioCameraSettings, share=_cam_share)
    camera_health: Group[CameraHealthSettings]      = Group(CameraHealthSettings)
    simulator    : Group[PlayerSettings]         = Group(PlayerSettings, share=[requested_fps.as_('fps')])
    frame_sync   : Group[CameraSyncSettings]      = Group(CameraSyncSettings, share=[requested_fps.as_('fps')])

    @property
    def cameras(self) -> list[HdTrioCameraSettings]:
        return [self.cam_0, self.cam_1, self.cam_2]


# ---------------------------------------------------------------------------
#  InOut group (OSC + 3 ArtNet controllers)
# ---------------------------------------------------------------------------

class _OscSoundSettings(OscSoundSettings):
    stage: Field[Stage] = Field(Stage.LERP)


class InOutGroup(BaseSettings):
    osc_sound:        Group[_OscSoundSettings]   = Group(_OscSoundSettings)
    artnet_0 :        Group[ArtNetBarsSettings]  = Group(ArtNetBarsSettings)
    artnet_1 :        Group[ArtNetBarsSettings]  = Group(ArtNetBarsSettings)
    artnet_2 :        Group[ArtNetBarsSettings]  = Group(ArtNetBarsSettings)

    @property
    def artnets(self) -> list[ArtNetBarsSettings]:
        return [self.artnet_0, self.artnet_1, self.artnet_2]


# ---------------------------------------------------------------------------
#  Pose feature groups
# ---------------------------------------------------------------------------

class BboxFeature(BaseSettings):
    frequency        : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency : Field[float] = Field(60.0)

    interpolator: Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])

class PointFeature(BaseSettings):
    frequency       : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency: Field[float] = Field(60.0)

    confidence_filter: Group[nodes.DualConfidenceFilterSettings] = Group(nodes.DualConfidenceFilterSettings)
    smoother         : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    prediction       : Group[nodes.PredictorSettings]         = Group(nodes.PredictorSettings)
    interpolator     : Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])

class AngleFeature(BaseSettings):
    frequency       : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency: Field[float] = Field(60.0)

    smoother    : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    prediction  : Group[nodes.PredictorSettings]         = Group(nodes.PredictorSettings)
    interpolator: Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])
    sticky      : Group[nodes.StickyFillerSettings]      = Group(nodes.StickyFillerSettings)

class VelocityFeature(BaseSettings):
    frequency       : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency: Field[float] = Field(60.0)

    extractor   : Group[nodes.AngleVelocityExtractorSettings] = Group(nodes.AngleVelocityExtractorSettings)
    smoother    : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    prediction  : Group[nodes.PredictorSettings]         = Group(nodes.PredictorSettings)
    interpolator: Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])
    sticky      : Group[nodes.StickyFillerSettings]      = Group(nodes.StickyFillerSettings)

class MotionFeature(BaseSettings):
    extractor     : Group[nodes.AngleMotionExtractorSettings] = Group(nodes.AngleMotionExtractorSettings)
    moving_average: Group[nodes.MovingAverageSmootherSettings] = Group(nodes.MovingAverageSmootherSettings)

class SimilarityFeature(BaseSettings):
    frequency       : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency: Field[float] = Field(60.0)
    max_players       : Field[int]   = Field(3, min=1, max=16, access=Field.INIT)

    window_similarity    : Group[analytics.WindowSimilaritySettings]      = Group(analytics.WindowSimilaritySettings)
    window_correlation   : Group[analytics.WindowCorrelationSettings]     = Group(analytics.WindowCorrelationSettings)
    smoother             : Group[nodes.EuroSmootherSettings]          = Group(nodes.EuroSmootherSettings)
    interpolator         : Group[nodes.ChaseInterpolatorSettings]     = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])
    sticky               : Group[nodes.SimilarityStickyFillerSettings] = Group(nodes.SimilarityStickyFillerSettings)


# ---------------------------------------------------------------------------
#  Perception group
# ---------------------------------------------------------------------------

class PerceptionGroup(BaseSettings):
    """The perception on the PC, in the order it runs: what its models run on, the person detector, the tracker, the
    players' boxes, the pose model and the mask, each model with its run, then the perception frame join."""
    max_players     : Field[int]       = Field(3, min=1, max=16, access=Field.INIT, visible=False)
    runtime      : Field[Runtime] = Field(Runtime.TRT, access=Field.INIT, description="Runtime the models run on")
    onnx_path       : Field[str]       = Field("data/models", access=Field.INIT, visible=False)
    engine_path     : Field[str]       = Field("data/models", access=Field.INIT, visible=False)
    verbose         : Field[bool]      = Field(False, access=Field.INIT, description="Report each model's times")

    _model_share: list = [runtime.as_('runner.runtime'), onnx_path.as_('runner.onnx_path'), engine_path.as_('runner.engine_path'),
                          verbose.as_('runner.verbose')]

    person_detector        : Group[PersonDetectorSettings]  = Group(PersonDetectorSettings, share=_model_share, description="The PC's person detector")
    tracker                : Group[PerCamTrackerSettings]   = Group(PerCamTrackerSettings, description="The PC's tracker")
    box_predictor          : Group[BoxPredictorSettings]    = Group(BoxPredictorSettings, description="The players' boxes: their age and prediction")
    pose_detector          : Group[PoseDetectorSettings]    = Group(PoseDetectorSettings, share=_model_share, defaults={"runner.interval": 2}, description="The PC's pose model")
    person_segmenter       : Group[PersonSegmenterSettings] = Group(PersonSegmenterSettings, share=_model_share, description="The mask")
    perception_frame_join  : Group[PerceptionFrameJoinSettings] = Group(PerceptionFrameJoinSettings)


# ---------------------------------------------------------------------------
#  Pose pipeline group
# ---------------------------------------------------------------------------

class PoseGroup(BaseSettings):
    max_players       : Field[int]       = Field(3, min=1, max=16, access=Field.INIT)
    frequency       : Field[float]     = Field(30.0, access=Field.INIT)
    output_frequency: Field[float]     = Field(60.0)

    _feature_share: list = [frequency, output_frequency]

    pose_pipeline   : Group[pipeline.PosePipelineSettings]    = Group(pipeline.PosePipelineSettings)
    bbox            : Group[BboxFeature]                      = Group(BboxFeature, share=_feature_share)
    point           : Group[PointFeature]                     = Group(PointFeature, share=_feature_share)
    angle           : Group[AngleFeature]                     = Group(AngleFeature, share=_feature_share)
    velocity        : Group[VelocityFeature]                  = Group(VelocityFeature, share=_feature_share)
    motion          : Group[MotionFeature]                    = Group(MotionFeature)
    similarity      : Group[SimilarityFeature]                = Group(SimilarityFeature, share=[frequency, output_frequency, max_players])
    window_raw      : Group[window.WindowNodeSettings]        = Group(window.WindowNodeSettings)
    window_clean    : Group[window.WindowNodeSettings]        = Group(window.WindowNodeSettings)
    window_smooth   : Group[window.WindowNodeSettings]        = Group(window.WindowNodeSettings)
    window_predict  : Group[window.WindowNodeSettings]        = Group(window.WindowNodeSettings)
    window_lerp     : Group[window.WindowNodeSettings]        = Group(window.WindowNodeSettings)


class _StagePoseRecorderSettings(PoseRecorderSettings):
    """The pose recorder's settings with the stage as this app's ``Stage``."""
    stage: Field[Stage] = Field(Stage.RAW)


class _IntroRecorderSettings(_StagePoseRecorderSettings):
    """Dedicated recorder for authoring the white example figure.

    Kept unshared from SessionGroup on purpose — its start/stop must not
    propagate to the sequencer and the session recorders.
    """
    stage:       Field[Stage] = Field(Stage.SMOOTH, description="Pipeline stage to record")
    output_path: Field[str]   = Field("intro", access=Field.INIT, description="Intro recordings directory")
    name:        Field[str]   = Field("intro", widget=Widget.input, description="Recording name suffix")


# ---------------------------------------------------------------------------
#  Session group (recording lifecycle: OSC, video & pose recorders)
# ---------------------------------------------------------------------------

class _ChunkedRecorderSettings(RecorderSettings):
    """The session's video recorder, its long recordings cut into chunks."""
    chunks: Group[ChunkSettings] = Group(ChunkSettings, defaults={"split_seconds": 10}, description="The recording's chunks")


class SessionGroup(BaseSettings):
    """App session group: its start, stop and split go to the video recorder, which splits its chunks, and to the pose recorder."""
    num_cams:   Field[int]   = Field(1, access=Field.INIT, description="Number of cameras")
    fps:           Field[float] = Field(30.0, access=Field.INIT, description="Camera frame rate")

    start:         Field[bool]  = Field(False, widget=Widget.button, description="Start session", pinned=Pinned.MAIN)
    stop:          Field[bool]  = Field(False, widget=Widget.button, description="Stop session")
    output_path:   Field[str]   = Field("recordings", access=Field.INIT, description="Recordings output directory")
    name:          Field[str]   = Field("", widget=Widget.input, description="Recording group ID", access=Field.READWRITE)
    split:         Field[bool]  = Field(False, widget=Widget.button, description="Split chunk", visible=False)

    _recorder_share: list = [start, stop, split, name, output_path]

    osc:        Group[OscReceiverSettings]     = Group(OscReceiverSettings)
    sequencer:  Group[ShowSequencerSettings]   = Group(ShowSequencerSettings, share=[start, stop])
    video:      Group[_ChunkedRecorderSettings] = Group(_ChunkedRecorderSettings, share=[start, stop, split.as_('chunks.split'), name, output_path, fps])
    pose:       Group[_StagePoseRecorderSettings] = Group(_StagePoseRecorderSettings, share=_recorder_share)


# ---------------------------------------------------------------------------
#  Flow and render settings (the flow chain; the center, the show, the monitors, the colors, the windows)
# ---------------------------------------------------------------------------

# Stage-aware subclasses — override Field[int] with Field[Stage] for dropdown UI
class _DataLayerSettings(render.DataLayerSettings):
    stage: Field[Stage] = Field(Stage.SMOOTH)

class _MotionTimeDrawSettings(render.MotionTimeDrawSettings):
    stage: Field[Stage] = Field(Stage.RAW, description="Pipeline stage for pose data")

class PerceptionMonitorPose(IntEnum):
    """The pose stage the perception monitor draws, or off."""
    OFF =       render.POSE_OFF
    RAW =       Stage.RAW
    CLEAN =     Stage.CLEAN
    SMOOTH =    Stage.SMOOTH
    PREDICT =   Stage.PREDICT
    LERP =      Stage.LERP

class _PerceptionMonitorSettings(render.PerceptionMonitorSettings):
    """The perception monitor, without a depth: it shows the color."""
    show:     Field[render.PerceptionMonitorView] = Field(render.PerceptionMonitorView.COLOR, visible=False, saved=False)
    colormap: Field[Colormap] = Field(Colormap.JET, visible=False, saved=False)
    pose:     Field[PerceptionMonitorPose] = Field(PerceptionMonitorPose.RAW, description="The pose stage drawn, or off")

class _PoseMonitorSettings(render.PoseMonitorSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="The pose stage drawn")
    data:  Group[_DataLayerSettings] = Group(_DataLayerSettings, share=[stage], description="The features over the pose")

class SnapPoint(IntEnum):
    """Body landmark that stays pinned in the output frame."""
    SHOULDERS = 0
    HIPS      = 1
    FEET      = 2


class ViewWindowSettings(BaseSettings):
    """ViewWindow, the window the view cuts from the camera image: the player's pose pinned, sized and turned in it,
    or a fixed window."""
    stage:              Field[Stage] = Field(Stage.SMOOTH, description="The pose stage the view follows, until the show hands one")
    stage_used:         Field[Stage] = Field(Stage.SMOOTH, access=Field.DISPLAY, description="The pose stage the show has the view follow")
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


class ViewMaskSettings(BaseSettings):
    """ViewMask, the player's mask cut at the window: its edge guided, blended over time, dilated, blurred."""
    blend_factor:   Field[float] = Field(0.2, min=0.0, max=1.0, description="Temporal blending strength (0=static, 1=instant)")
    dilation_steps: Field[int]   = Field(0, min=-10, max=10, description="Mask dilation iterations (positive=expand, negative=shrink)")
    blur_steps:     Field[int]   = Field(0, min=0, max=10, description="Number of blur iterations")
    blur_sigma:     Field[float] = Field(1.7, min=0.0, max=20.0, description="Blur's Gaussian per iteration (pixels)")
    guided_radius:  Field[float] = Field(0.0, min=0.0, max=8.0, step=0.25, block=True, description="How far the image moves the mask's edge to its own, in the source mask's pixels; 0 = off")
    edge_contrast:  Field[float] = Field(0.03, min=0.001, max=0.3, step=0.001, description="The image's brightness spread (0 to 1) above which the mask's edge follows the image's")


class ViewCropSettings(BaseSettings):
    """ViewCrop, the camera image cut at the window: blended over time, masked."""
    blend_factor:   Field[float] = Field(0.2, min=0.0, max=1.0, description="Camera frame temporal blending")
    mask_opacity:   Field[float] = Field(1.0, min=0.0, max=1.0, description="Mask alpha strength")
    use_mask:       Field[bool]  = Field(True, description="Apply mask to camera output")


class ViewLayerSettings(render.StageLayerSettings):
    """The view's size; its window, mask and crop in their panels, in the order the view runs them."""
    width:  Field[int] = Field(1080, min=32, max=4096, step=8, description="The view's width (pixels)")
    height: Field[int] = Field(1920, min=32, max=4096, step=8, description="The view's height (pixels)")
    window: Group[ViewWindowSettings] = Group(ViewWindowSettings)
    mask:   Group[ViewMaskSettings]   = Group(ViewMaskSettings)
    crop:   Group[ViewCropSettings]   = Group(ViewCropSettings)


class ForegroundLayerSettings(BaseSettings):
    """ForegroundLayer, the player's image on the view for the show: graded, cut in bands, colorized toward the track
    color."""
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
    colorize:       Field[float] = Field(0.96, min=0.0, max=1.0, description="Colorize toward the track color (0.0 = off)")
    # Post
    sharpen:        Field[float] = Field(0.0, min=0.0, max=2.0, description="Sharpen result (0.0 = off)")
    use_mask:       Field[bool]  = Field(True, description="Apply mask to foreground")


class IntroSequenceSettings(BaseSettings):
    """Settings for prerecorded pose overlay during the show's intro states."""
    verbose:           Field[bool]      = Field(False, description="Log start/stop events")
    loop:              Field[bool]      = Field(False, description="Loop recording continuously")
    intro_path:        Field[str]       = Field("intro", access=Field.INIT, description="Path to intro recordings folder")
    refresh_path:      Field[bool]      = Field(False, widget=Widget.button, description="Refresh intro folder list")
    available_folders: Field[list[str]] = Field([""], access=Field.DISPLAY, visible=False, description="Available intro recordings")
    folder:            Field[str]       = Field("", widget=Widget.text_select, options=available_folders, description="Selected intro recording")
    source_track:      Field[int]       = Field(0, min=0, max=7, description="Track ID to use from recording", access=Field.READWRITE)

    # -- authoring a new intro recording --
    record_track:      Field[int]       = Field(1, min=0, max=7, description="Camera to record the intro from — set source_track to match when playing it back")
    record_start:      Field[ShowState] = Field(ShowState.WHITE_POSE, block=True, description="Show state where recording begins")
    record_end:        Field[ShowState] = Field(ShowState.ENJOY_IN, description="Last show state recorded (inclusive)")
    arm_record:        Field[bool]      = Field(False, description="Record the next show's window into a new intro folder", access=Field.READWRITE, saved=False)
    recorder:          Group[_IntroRecorderSettings]     = Group(_IntroRecorderSettings)

    color:             Field[Color]     = Field(Color(1.0, 1.0, 1.0), description="Skeleton color for intro overlay")
    pose:              Group[render.ViewPoseLayerSettings]  = Group(render.ViewPoseLayerSettings)


class HdTrioWindowManagerSettings(WindowManagerSettings):
    """The render's windows: window 0 the operator's, windows 1-3 the cameras'"""
    latency: Field[float] = Field(float('nan'), access=Field.DISPLAY, pinned=Pinned.MAIN, label="Segmentations", description="Capture of an image to the swap that first shows it with its mask, average (ms)")
    window_0: Group[WindowSettings]        = Group(WindowSettings)
    window_1: Group[WindowSettings]        = Group(WindowSettings)
    window_2: Group[WindowSettings]        = Group(WindowSettings)
    window_3: Group[WindowSettings]        = Group(WindowSettings)


class Monitor(IntEnum):
    """The monitors, in the chain's order: the perception's with the cameras' readings, each flow stage's two, the
    show's layers on the view (the foreground, the center pose, the silhouette), the show, the timings, and the pose's
    with the motion time. Each one's settings are `MonitorsSettings`' group of its
    name in lower case; the readings and the show have none."""
    PERCEPTION_0 =      0
    PERCEPTION_1 =      auto()
    CAMERA_READINGS =   auto()
    VIEW_0 =            auto()
    VIEW_1 =            auto()
    COLOR_0 =           auto()
    COLOR_1 =           auto()
    FOREGROUND =        auto()
    VIEW_POSE =         auto()
    SILHOUETTE =        auto()
    MOTION_0 =          auto()
    MOTION_1 =          auto()
    BRIDGE_0 =          auto()
    BRIDGE_1 =          auto()
    SHOW =              auto()
    FLUID_0 =           auto()
    FLUID_1 =           auto()
    TIME_SERIES =       auto()
    POSE_0 =            auto()
    POSE_1 =            auto()
    MOTION_TIME =       auto()


class MonitorsSettings(BaseSettings):
    """Each monitor's settings, named after it (`Monitor`), in the chain's order."""
    perception_0: Group[_PerceptionMonitorSettings]    = Group(_PerceptionMonitorSettings, description="The perception's first monitor, what the camera delivered")
    perception_1: Group[_PerceptionMonitorSettings]    = Group(_PerceptionMonitorSettings, description="The perception's second monitor, what the camera delivered")
    view_0:       Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The view stage's first monitor")
    view_1:       Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The view stage's second monitor")
    color_0:      Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The color stage's first monitor")
    color_1:      Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The color stage's second monitor")
    foreground:   Group[ForegroundLayerSettings]       = Group(ForegroundLayerSettings, description="The player's foreground on the view, colorized, which the silhouette takes")
    view_pose:    Group[render.ViewPoseLayerSettings]  = Group(render.ViewPoseLayerSettings, description="The player's pose on the view, the center pose")
    silhouette:   Group[render.SimilaritySilhouetteLayerSettings] = Group(render.SimilaritySilhouetteLayerSettings, description="The players' silhouettes, the own one's foreground and the others' masks by their similarity")
    motion_0:     Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The motion stage's first monitor")
    motion_1:     Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The motion stage's second monitor")
    bridge_0:     Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The bridge stage's first monitor")
    bridge_1:     Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The bridge stage's second monitor")
    fluid_0:      Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The fluid stage's first monitor")
    fluid_1:      Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The fluid stage's second monitor")
    time_series:  Group[render.TimeSeriesLayerSettings] = Group(render.TimeSeriesLayerSettings, description="The timings over time")
    pose_0:       Group[_PoseMonitorSettings]          = Group(_PoseMonitorSettings, description="The pose's first monitor, the pose after the pipeline")
    pose_1:       Group[_PoseMonitorSettings]          = Group(_PoseMonitorSettings, description="The pose's second monitor, the pose after the pipeline")
    motion_time:  Group[_MotionTimeDrawSettings]       = Group(_MotionTimeDrawSettings, description="Each player's motion time, as text")


class ViewportsSettings(render.ViewportsSettings):
    """The viewports in the operator's window, each a row of the cameras with its monitors, the bottom layer first;
    viewport 0 is the output, which windows 1-3 show, a camera each."""
    viewport_0: Field[list[Monitor]] = Field([Monitor.SHOW], widget=Widget.layer_list, label="Viewport 0 · output", description="The output's monitors, the bottom layer first")
    viewport_1: Field[list[Monitor]] = Field([Monitor.PERCEPTION_0, Monitor.CAMERA_READINGS], widget=Widget.layer_list, description="Viewport 1's monitors, the bottom layer first")
    viewport_2: Field[list[Monitor]] = Field([], element=Monitor, widget=Widget.layer_list, description="Viewport 2's monitors, the bottom layer first")
    viewport_3: Field[list[Monitor]] = Field([], element=Monitor, widget=Widget.layer_list, description="Viewport 3's monitors, the bottom layer first")


class RenderSettings(BaseSettings):
    """The render: the freeze, the viewports, the intro figure, the colors, the monitors, whose cards open in the
    viewports' lists, and the windows."""
    stage:       Field[Stage] = Field(Stage.LERP, description="Pipeline stage for flow/fluid/color layers")
    num_cams:    Field[int]   = Field(3, access=Field.INIT, visible=False, description="Number of cameras")
    max_players: Field[int]   = Field(3, access=Field.INIT, visible=False, description="Number of players")
    freeze_frame: Field[bool] = Field(False, description="Hold the last frame and all the monitors show; a changed setting shows on it")
    viewports: Group[ViewportsSettings]       = Group(ViewportsSettings, description="The viewports in the operator's window, each a list of its monitors, the bottom layer first")
    intro_sequence: Group[IntroSequenceSettings] = Group(IntroSequenceSettings)
    colors : Group[render.ColorSettings]      = Group(render.ColorSettings)
    monitors: Group[MonitorsSettings]         = Group(MonitorsSettings, layers=True)
    window : Group[HdTrioWindowManagerSettings] = Group(HdTrioWindowManagerSettings)


class FlowSettings(BaseSettings):
    """The flow chain, in its order: the view, the color, the motion, the bridge and the fluid; the LUT the show is
    drawn through."""
    view   : Group[ViewLayerSettings]            = Group(ViewLayerSettings)
    color  : Group[render.StageLayerSettings]    = Group(render.StageLayerSettings, description="The density's color, the player's track color")
    motion : Group[render.Motion2DLayerSettings] = Group(render.Motion2DLayerSettings)
    bridge : Group[render.Bridge2DLayerSettings] = Group(render.Bridge2DLayerSettings)
    fluid  : Group[render.Fluid2DLayerSettings]  = Group(render.Fluid2DLayerSettings)
    lut    : Group[render.LutSettings]           = Group(render.LutSettings, description="The LUT the show, the fluid and the silhouette, is drawn through")


# ---------------------------------------------------------------------------
#  Root settings
# ---------------------------------------------------------------------------


class SetupSettings(BaseSettings):
    """The machine and the site: the cameras, the pose, the flow, the render with its windows and the links."""
    max_players: Field[int]   = Field(3, access=Field.INIT)
    num_cams   : Field[int]   = Field(3, access=Field.INIT, description="Number of cameras")
    input_fps  : Field[float] = Field(30.0, min=1.0, max=120.0, access=Field.INIT)
    render_fps : Field[float] = Field(60.0, access=Field.READWRITE)

    camera : Group[OakGroup]     = Group(OakGroup, share=[num_cams, input_fps.as_('requested_fps')])
    perception: Group[PerceptionGroup] = Group(PerceptionGroup, share=[max_players], description="The perception on the PC")
    inout  : Group[InOutGroup]   = Group(InOutGroup)
    pose   : Group[PoseGroup]    = Group(PoseGroup, share=[max_players, input_fps.as_('frequency'), render_fps.as_('output_frequency')])
    flow   : Group[FlowSettings]    = Group(FlowSettings, share=[input_fps.as_('motion.fps')], files=True)      # the chain, in files of its own
    render : Group[RenderSettings]  = Group(RenderSettings, share=[max_players, num_cams])
    panel : Group[PanelSettings] = Group(PanelSettings)
    session: Group[SessionGroup] = Group(SessionGroup, share=[num_cams, input_fps.as_('fps')])


class Settings(BaseSettings):
    setup: Group[SetupSettings] = Group(SetupSettings)
