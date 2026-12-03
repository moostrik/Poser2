"""HD Trio's settings tree, its root ``Settings``, which holds ``setup``; its files in ``apps/hd_trio/data/settings/setup/``."""

from enum import IntEnum, auto
from typing import Any

from modules.settings import BaseSettings, Field, Group, Pinned, Widget
from modules.panel import PanelSettings
from modules.camera import CameraHealthSettings, CameraResolution, ModelChain
from modules.camera.oakd import ColorSensorSettings, OakCameraSettings, WarpSettings
from modules.recording import ChunkTimerSettings, PlayerSettings, RecorderSettings, Track
from modules import render
from modules.inout import OscSoundSettings, OscReceiverSettings
from modules.utils import Color
from modules.tracker import PerCamTrackerSettings
from modules.pose import nodes, pipeline, trackers, window, analytics, PoseRecorderSettings
from modules.perception import CameraSyncSettings, CropExtractorSettings, PerceptionFrameJoinSettings, BoxPredictionPerceptionSettings, ModelType, \
    OptionalPersonDetectorSettings, PersonDetectorThresholdSettings, PoseEstimatorSettings, PoseModelSettings, SegmenterSettings
from modules.gl import BlendState
from modules.window import WindowManagerSettings, WindowSettings
from .flow import GradientFlowSettings, Fluid2DSettings, bridge_2d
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
    state:          Field[ShowState]   = Field(ShowState.OUTRO, access=Field.READ, description="Current state", newline=True)
    state_progress: Field[float]       = Field(0.0, min=0.0, max=1.0, widget=Widget.slider, access=Field.READ, description="State progress")
    progress:       Field[float]       = Field(0.0, min=0.0, max=1.0, widget=Widget.slider, access=Field.READ, description="Overall progress")
    start:          Field[bool]        = Field(False, widget=Widget.button, description="Start show", newline=True)
    stop:           Field[bool]        = Field(False, widget=Widget.button, description="Stop show")
    skip:           Field[bool]        = Field(False, widget=Widget.button, description="Skip to next state")
    loop:           Field[bool]        = Field(False, description="Loop show back to start")


# ---------------------------------------------------------------------------
#  Layers enum  (defines which render layers this app uses)
# ---------------------------------------------------------------------------

class Layers(IntEnum):
    # source layers
    cam_image =     0
    cam_mask =      auto()
    cam_foreground = auto()
    cam_crop =      auto()
    # composite layers
    tracker =       auto()
    pose =          auto()
    cam_readings =  auto()   # each camera's frame rate, tilt and roll error, over its own view
    # center layers
    center_geometry = auto()
    center_cam =    auto()
    center_mask =   auto()
    center_foreground = auto()
    center_pose =   auto()
    # intro overlay
    intro_pose =    auto()
    # data layers
    data_B_W =      auto()
    data_B_F =      auto()
    data_A_W =      auto()
    data_A_F =      auto()
    data_time =     auto()
    # composition layers
    color_mask =    auto()
    motion =        auto()
    bridge =        auto()
    fluid =         auto()
    composite =     auto()


# ---------------------------------------------------------------------------
#  Layer selection settings
# ---------------------------------------------------------------------------

class LayerSettings(BaseSettings):
    preview: Field[list[Layers]] = Field([Layers.composite], description="Layers drawn in the preview viewports", widget=Widget.playlist)
    final:   Field[list[Layers]] = Field([Layers.composite], description="Layers drawn on the output monitors", widget=Widget.playlist)


# ---------------------------------------------------------------------------
#  Oak camera group (3 cameras)
# ---------------------------------------------------------------------------

class HdTrioCameraSettings(OakCameraSettings):
    """One of hd_trio's color OAK-Ds: an OAK-D's settings, its color controls and its device warp's calibration."""
    color_sensor: Group[ColorSensorSettings] = Group(ColorSensorSettings)
    warp:         Group[WarpSettings]        = Group(WarpSettings)


class OakGroup(BaseSettings):
    num_cams       : Field[int]            = Field(1, access=Field.INIT, visible=False, description="Number of cameras")
    fps               : Field[float]           = Field(30.0, min=1.0, max=120.0, access=Field.INIT, description="Camera frame rate")
    model_chain       : Field[ModelChain]      = Field(ModelChain.DETECTOR, access=Field.INIT, description="Models on the cameras: OFF, or DETECTOR (YOLO and its tracker, on the devices)")
    color             : Field[bool]            = Field(True, access=Field.INIT, description="Color camera (False = mono)")
    square            : Field[bool]            = Field(True, access=Field.INIT, description="Use square aspect ratio")
    resolution        : Field[CameraResolution] = Field(CameraResolution.P1080, access=Field.INIT, description="Sensor mode. P720 and P800 on both sensors, P1080 color only.")
    sim_enabled: Field[bool]            = Field(False, access=Field.INIT, description="Enable simulation mode")
    replay            : Field[bool]            = Field(False, access=Field.INIT, description="Play on the host without an OAK device: detector and tracker in software")
    model_path        : Field[str]             = Field("data/models", access=Field.INIT, visible=False, description="Model files directory")

    straighten        : Field[bool]            = Field(False, widget=Widget.button, description="Straighten every camera: each warp rebuilt from its IMU reading (reopens them)")

    _cam_share: list = [fps, color, square, model_chain, resolution, model_path]

    cam_0        : Group[HdTrioCameraSettings]         = Group(HdTrioCameraSettings, share=_cam_share)
    cam_1        : Group[HdTrioCameraSettings]         = Group(HdTrioCameraSettings, share=_cam_share)
    cam_2        : Group[HdTrioCameraSettings]         = Group(HdTrioCameraSettings, share=_cam_share)
    camera_health: Group[CameraHealthSettings]      = Group(CameraHealthSettings)
    simulator    : Group[PlayerSettings]         = Group(PlayerSettings, share=[num_cams, fps], defaults={"expected_tracks": [Track.VIDEO, Track.TRACKLETS]})
    person_detector: Group[PersonDetectorThresholdSettings] = Group(PersonDetectorThresholdSettings, description="The person detector's thresholds, the camera's and the PC's")
    tracker      : Group[PerCamTrackerSettings]  = Group(PerCamTrackerSettings)
    frame_sync   : Group[CameraSyncSettings]      = Group(CameraSyncSettings, share=[fps])
    tracklet_sync: Group[CameraSyncSettings]      = Group(CameraSyncSettings, share=[fps])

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

    window_similarity    : Group[analytics.WindowSimilaritySettings]      = Group(analytics.WindowSimilaritySettings, share=[max_players])
    window_correlation   : Group[analytics.WindowCorrelationSettings]     = Group(analytics.WindowCorrelationSettings, share=[max_players])
    smoother             : Group[nodes.EuroSmootherSettings]          = Group(nodes.EuroSmootherSettings)
    interpolator         : Group[nodes.ChaseInterpolatorSettings]     = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])
    sticky               : Group[nodes.SimilarityStickyFillerSettings] = Group(nodes.SimilarityStickyFillerSettings)


# ---------------------------------------------------------------------------
#  Pose pipeline group
# ---------------------------------------------------------------------------

class PcGroup(BaseSettings):
    """What only the PC runs by: its models' runtime and files, and each model's run and the mask, in the order they run."""
    max_players     : Field[int]       = Field(3, min=1, max=16, access=Field.INIT, visible=False)
    model_type      : Field[ModelType] = Field(ModelType.TRT, access=Field.INIT, description="Runtime the models run on")
    onnx_path       : Field[str]       = Field("data/models", access=Field.INIT, visible=False)
    engine_path     : Field[str]       = Field("data/models", access=Field.INIT, visible=False)
    verbose         : Field[bool]      = Field(False, access=Field.INIT, description="Report each model's times")
    interval        : Field[int]       = Field(1, min=1, max=8, description="Frames from one run to the next, the pose's and the mask's alike")
    offset          : Field[int]       = Field(0, min=0, max=7, description="Frames the pose's and the mask's turn is shifted, to alternate with the detector")

    _model_share: list = [model_type, onnx_path, engine_path, verbose]
    _batch_share: list = [max_players, *_model_share, interval, offset]      # every mask has its pose

    person_detector  : Group[OptionalPersonDetectorSettings]  = Group(OptionalPersonDetectorSettings, share=_model_share, description="The PC's person detector, live and in playback")
    pose             : Group[PoseEstimatorSettings]           = Group(PoseEstimatorSettings, share=_batch_share, description="The PC's pose model")
    segmentation_crop: Group[CropExtractorSettings]           = Group(CropExtractorSettings, share=[max_players], description="The mask's crop")
    segmentation     : Group[SegmenterSettings]               = Group(SegmenterSettings, share=_batch_share, description="The mask")


class PoseGroup(BaseSettings):
    max_players       : Field[int]       = Field(3, min=1, max=16, access=Field.INIT)
    frequency       : Field[float]     = Field(30.0, access=Field.INIT)
    output_frequency: Field[float]     = Field(60.0)

    _feature_share: list = [frequency, output_frequency]

    pose            : Group[PoseModelSettings]                = Group(PoseModelSettings, description="The pose model")
    perception      : Group[BoxPredictionPerceptionSettings]  = Group(BoxPredictionPerceptionSettings)
    pose_crop       : Group[CropExtractorSettings]            = Group(CropExtractorSettings, share=[max_players])
    perception_frame_join: Group[PerceptionFrameJoinSettings]   = Group(PerceptionFrameJoinSettings)
    pose_pipeline   : Group[pipeline.PosePipelineSettings]    = Group(pipeline.PosePipelineSettings)
    angle_extractor : Group[nodes.AngleExtractorSettings]     = Group(nodes.AngleExtractorSettings)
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
#  Session group (recording lifecycle: OSC, timer, video & pose recorders)
# ---------------------------------------------------------------------------

class SessionGroup(BaseSettings):
    """App session group — composes ChunkTimerSettings with app-specific recorders."""
    num_cams:   Field[int]   = Field(1, access=Field.INIT, description="Number of cameras")
    fps:           Field[float] = Field(30.0, access=Field.INIT, description="Camera frame rate")

    start:         Field[bool]  = Field(False, widget=Widget.button, description="Start session", pinned=Pinned.MAIN)
    stop:          Field[bool]  = Field(False, widget=Widget.button, description="Stop session")
    output_path:   Field[str]   = Field("recordings", access=Field.INIT, description="Recordings output directory")
    name:          Field[str]   = Field("", widget=Widget.input, description="Recording group ID", access=Field.READWRITE)
    split:         Field[bool]  = Field(False, widget=Widget.button, description="Split chunk", visible=False)
    split_seconds: Field[float] = Field(10, min=1, max=60, widget=Widget.number, description="Split recording into chunks of this length (seconds)")

    _session_share:  list = [start, stop, split, split_seconds]
    _recorder_share: list = [start, stop, split, name, output_path]

    osc:        Group[OscReceiverSettings]     = Group(OscReceiverSettings)
    control:    Group[ChunkTimerSettings]      = Group(ChunkTimerSettings, share=_session_share)
    sequencer:  Group[ShowSequencerSettings]   = Group(ShowSequencerSettings, share=[start, stop])
    video:      Group[RecorderSettings]        = Group(RecorderSettings, share=_recorder_share + [num_cams, fps])
    pose:       Group[_StagePoseRecorderSettings] = Group(_StagePoseRecorderSettings, share=_recorder_share)


# ---------------------------------------------------------------------------
#  Render settings (layer settings, center, flow, fluid, colors, window)
# ---------------------------------------------------------------------------

# Stage-aware subclasses — override Field[int] with Field[Stage] for dropdown UI
class _DataLayerSettings(render.DataLayerSettings):
    stage: Field[Stage] = Field(Stage.SMOOTH)

class _MotionTimeDrawSettings(render.MotionTimeDrawSettings):
    stage: Field[Stage] = Field(Stage.RAW, description="Pipeline stage for pose data")

class _TrackerCompositorSettings(render.TrackerCompositorSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="Pipeline stage for pose data")
    box_stage: Field[Stage] = Field(Stage.RAW, description="Pipeline stage of the bounding boxes")

class _PoseCompositorSettings(render.PoseCompositorSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="Pipeline stage for camera crop")
    back_stage: Field[Stage] = Field(Stage.CLEAN, description="Pipeline stage of the back line (black, 3x wide)")
    middle_stage: Field[Stage] = Field(Stage.SMOOTH, description="Pipeline stage of the middle line (white, 2x wide)")
    front_stage: Field[Stage] = Field(Stage.PREDICT, description="Pipeline stage of the front line (track color)")

class SnapPoint(IntEnum):
    """Body landmark that stays pinned in the output frame."""
    SHOULDERS = 0
    HIPS      = 1
    FEET      = 2


class CenterGeometrySettings(BaseSettings):
    """Configuration for CenterGeometry anchor point positioning."""
    stage:              Field[Stage] = Field(Stage.SMOOTH, description="Pose data pipeline stage", access=Field.READWRITE)
    target_x:           Field[float] = Field(0.5, min=0.0, max=1.0, description="Horizontal position of the pinned point in the output")
    target_y:           Field[float] = Field(0.33, min=0.0, max=1.0, description="Vertical position of the pinned point in the output")
    target_size:        Field[float] = Field(0.27, min=0.01, max=1.0, description="Torso height as a fraction of output height (zoom)")
    dst_aspectratio:    Field[float] = Field(0.5625, min=0.5, max=2.0, description="Output aspect ratio (9/16 = 0.5625)")
    torso_upright:      Field[bool] = Field(True, description="Straighten the torso to vertical; off, it tilts with the body", newline=True)
    snap_point:         Field[SnapPoint] = Field(SnapPoint.SHOULDERS, description="Body point pinned in the frame; scale and rotation from the torso")
    follow_pose:        Field[bool] = Field(True, description="The view follows the pose; off, it is a fixed window of the camera image", newline=True)
    fixed_x:            Field[float] = Field(0.5, min=0.0, max=1.0, description="Fixed window's center across the camera image")
    fixed_y:            Field[float] = Field(0.5, min=0.0, max=1.0, description="Fixed window's center down the camera image")
    fixed_height:       Field[float] = Field(1.0, min=0.05, max=2.0, description="Fixed window's height, as a fraction of the camera image's")


class CenterMaskLayerSettings(BaseSettings):
    """Configuration for CenterMaskLayer temporal blending and blur."""
    blend_factor:   Field[float] = Field(0.2, min=0.0, max=1.0, description="Temporal blending strength (0=static, 1=instant)")
    dilation_steps: Field[int]   = Field(0, min=-10, max=10, description="Mask dilation iterations (positive=expand, negative=shrink)")
    blur_steps:     Field[int]   = Field(0, min=0, max=10, description="Number of blur iterations")
    blur_sigma:     Field[float] = Field(1.7, min=0.0, max=20.0, description="Blur's Gaussian per iteration (pixels)")
    guided_radius:  Field[float] = Field(0.0, min=0.0, max=8.0, step=0.25, newline=True, description="How far the image moves the mask's edge to its own, in the source mask's pixels; 0 = off")
    edge_contrast:  Field[float] = Field(0.03, min=0.001, max=0.3, step=0.001, description="The image's brightness spread (0 to 1) above which the mask's edge follows the image's")


class CenterCamLayerSettings(BaseSettings):
    """Configuration for CenterCamLayer camera rendering."""
    blend_factor:   Field[float] = Field(0.2, min=0.0, max=1.0, description="Camera frame temporal blending")
    mask_opacity:   Field[float] = Field(1.0, min=0.0, max=1.0, description="Mask alpha strength")
    use_mask:       Field[bool]  = Field(True, description="Apply mask to camera output")


class CenterForegroundLayerSettings(BaseSettings):
    """Configuration for CenterForegroundLayer: its colorize."""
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


# The flow's stage layers' settings, hd_trio's copy (render/layers/flow)
class StageLayerSettings(BaseSettings):
    """What every stage layer's settings hold, first on its panel: the reset. Each stage declares its
    working size itself (`width`, `height`, the 3D fluid's `depth`), after the switches it puts first."""
    reset: Field[bool] =    Field(False, widget=Widget.button, description="Start the stage from rest")


class MotionLayerSettings(StageLayerSettings):
    """What the 2D and the 3D motion layer share; each adds its optical flow's group."""
    guard: Field[bool] =                    Field(True, description="Set non-finite values to 0, count and log them; off once the motion is stable")
    width: Field[int] =                     Field(512, min=32, max=4096, step=32, description="Optical flow processing width")
    height: Field[int] =                    Field(288, min=32, max=4096, step=32, description="Optical flow processing height")
    fps: Field[float] =                     Field(30.0, min=1.0, max=120.0, access=Field.INIT, visible=False, description="Camera frame rate the capture gaps are held around")


class BridgeLayerSettings(StageLayerSettings):
    """What the 2D and the 3D bridge layer share; each adds its bridges' groups."""
    width: Field[int] =     Field(2160, min=32, max=4096, step=32, description="Width the bridge writes its outputs at")
    height: Field[int] =    Field(3840, min=32, max=4096, step=32, description="Height the bridge writes its outputs at")


class FluidLayerSettings(StageLayerSettings):
    """What the 2D and the 3D fluid layer share; each adds its fluid's group, and its `blend_mode` where its
    panel puts the drawing."""


class Motion2DLayerSettings(GradientFlowSettings, MotionLayerSettings):
    """Configuration for Motion2DLayer: the stage's settings and its flow's own, one panel, the stage's first."""
    guard: Field[bool] = Field(False, visible=False, description="The 2D flow has no guard")


class Bridge2DLayerSettings(BridgeLayerSettings):
    """Configuration for Bridge2DLayer: each bridge's group."""
    trail       = Group(bridge_2d.SmoothTrailSettings)
    density     = Group(bridge_2d.DensityBridgeSettings)
    temperature = Group(bridge_2d.TemperatureBridgeSettings)


class Fluid2DLayerSettings(Fluid2DSettings, FluidLayerSettings):
    """Configuration for Fluid2DLayer: the stage's settings and its fluid's own, one panel, the stage's
    first; the stage's width and height are the fluid's simulation grid."""
    blend_mode: Field[BlendState.BlendMode] =    Field(BlendState.BlendMode.ADD, newline=True, description="How the show is drawn over the layers before it")


class LayerGroup(BaseSettings):
    select: Group[LayerSettings]                 = Group(LayerSettings)
    composite: Group[render.LayerCompositorSettings] = Group(render.LayerCompositorSettings)

class DataGroup(BaseSettings):
    a: Group[_DataLayerSettings] = Group(_DataLayerSettings)
    b: Group[_DataLayerSettings] = Group(_DataLayerSettings)

class PreviewGroup(BaseSettings):
    tracker: Group[_TrackerCompositorSettings] = Group(_TrackerCompositorSettings)
    pose   : Group[_PoseCompositorSettings]    = Group(_PoseCompositorSettings)

class CenterGroup(BaseSettings):
    # Received from RenderSettings and passed on to the color mask.
    similarity_scale: Field[float] = Field(1.0, min=0.0, max=1.0, visible=False, description="Cross-camera response")

    geometry: Group[CenterGeometrySettings]                 = Group(CenterGeometrySettings)
    mask    : Group[CenterMaskLayerSettings]                = Group(CenterMaskLayerSettings)
    cam     : Group[CenterCamLayerSettings]                 = Group(CenterCamLayerSettings)
    foreground: Group[CenterForegroundLayerSettings]        = Group(CenterForegroundLayerSettings)
    pose    : Group[render.ViewPoseLayerSettings]           = Group(render.ViewPoseLayerSettings)
    color   : Group[render.SimilaritySilhouetteLayerSettings]        = Group(render.SimilaritySilhouetteLayerSettings, share=[similarity_scale])

class IntroSequenceSettings(BaseSettings):
    """Settings for prerecorded pose overlay during the show's intro states."""
    verbose:           Field[bool]      = Field(False, description="Log start/stop events")
    loop:              Field[bool]      = Field(False, description="Loop recording continuously")
    intro_path:        Field[str]       = Field("intro", access=Field.INIT, description="Path to intro recordings folder")
    refresh_path:      Field[bool]      = Field(False, widget=Widget.button, description="Refresh intro folder list")
    available_folders: Field[list[str]] = Field([""], access=Field.READ, visible=False, description="Available intro recordings")
    folder:            Field[str]       = Field("", widget=Widget.text_select, options=available_folders, description="Selected intro recording")
    source_track:      Field[int]       = Field(0, min=0, max=7, description="Track ID to use from recording", access=Field.READWRITE)

    # -- authoring a new intro recording --
    record_track:      Field[int]       = Field(1, min=0, max=7, description="Camera to record the intro from — set source_track to match when playing it back")
    record_start:      Field[ShowState] = Field(ShowState.WHITE_POSE, newline=True, description="Show state where recording begins")
    record_end:        Field[ShowState] = Field(ShowState.ENJOY_IN, description="Last show state recorded (inclusive)")
    arm_record:        Field[bool]      = Field(False, widget=Widget.toggle, description="Record the next show's window into a new intro folder", access=Field.READWRITE, saved=False)
    recorder:          Group[_IntroRecorderSettings]     = Group(_IntroRecorderSettings)

    color:             Field[Color]     = Field(Color(1.0, 1.0, 1.0), description="Skeleton color for intro overlay")
    pose:              Group[render.ViewPoseLayerSettings]  = Group(render.ViewPoseLayerSettings)


class HdTrioWindowManagerSettings(WindowManagerSettings):
    """The render's windows: window 0 the operator's, windows 1-3 the cameras'"""
    latency: Field[float] = Field(float('nan'), access=Field.READ, pinned=Pinned.MAIN, label="Segmentations", description="Capture of an image to the swap that first shows it with its mask, average (ms)")
    window_0: Group[WindowSettings]        = Group(WindowSettings)
    window_1: Group[WindowSettings]        = Group(WindowSettings)
    window_2: Group[WindowSettings]        = Group(WindowSettings)
    window_3: Group[WindowSettings]        = Group(WindowSettings)


class RenderSettings(BaseSettings):
    stage:       Field[Stage] = Field(Stage.LERP, description="Pipeline stage for flow/fluid/color layers")
    similarity_scale: Field[float] = Field(1.0, min=0.0, max=1.0, description="Cross-camera response for fluid and color mask (driven per show state)", access=Field.READWRITE)
    num_cams:    Field[int]   = Field(3, access=Field.INIT, visible=False, description="Number of cameras")
    max_players: Field[int]   = Field(3, access=Field.INIT, visible=False, description="Number of players")
    input_fps:   Field[float] = Field(30.0, min=1.0, max=120.0, access=Field.INIT, visible=False, description="Camera frame rate")
    layer  : Group[LayerGroup]                = Group(LayerGroup)
    data   : Group[DataGroup]                 = Group(DataGroup)
    data_time: Group[_MotionTimeDrawSettings] = Group(_MotionTimeDrawSettings, description="Each player's motion time, as text")
    preview: Group[PreviewGroup]              = Group(PreviewGroup)
    center : Group[CenterGroup]               = Group(CenterGroup, share=[similarity_scale])
    intro_sequence: Group[IntroSequenceSettings] = Group(IntroSequenceSettings)
    motion : Group[Motion2DLayerSettings]     = Group(Motion2DLayerSettings, share=[input_fps.as_('fps')])
    bridge : Group[Bridge2DLayerSettings]     = Group(Bridge2DLayerSettings)
    fluid  : Group[Fluid2DLayerSettings]      = Group(Fluid2DLayerSettings)
    colors : Group[render.ColorSettings]      = Group(render.ColorSettings)
    window : Group[HdTrioWindowManagerSettings] = Group(HdTrioWindowManagerSettings)


# ---------------------------------------------------------------------------
#  Root settings
# ---------------------------------------------------------------------------


class SetupSettings(BaseSettings):
    """The machine and the site: the cameras, the pose, the render with its windows and the links."""
    max_players: Field[int]   = Field(3, access=Field.INIT)
    num_cams   : Field[int]   = Field(3, access=Field.INIT, description="Number of cameras")
    input_fps  : Field[float] = Field(30.0, min=1.0, max=120.0, access=Field.INIT)
    render_fps : Field[float] = Field(60.0, access=Field.READWRITE)

    camera : Group[OakGroup]     = Group(OakGroup, share=[num_cams, input_fps.as_('fps')])
    inout  : Group[InOutGroup]   = Group(InOutGroup)
    pc     : Group[PcGroup]      = Group(PcGroup, share=[max_players], description="What only the PC runs by")
    pose   : Group[PoseGroup]    = Group(PoseGroup, share=[max_players, input_fps.as_('frequency'), render_fps.as_('output_frequency')])
    render : Group[RenderSettings]  = Group(RenderSettings, share=[max_players, num_cams, input_fps])
    panel : Group[PanelSettings] = Group(PanelSettings)
    session: Group[SessionGroup] = Group(SessionGroup, share=[num_cams, input_fps.as_('fps')])


class Settings(BaseSettings):
    setup: Group[SetupSettings] = Group(SetupSettings)
