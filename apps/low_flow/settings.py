"""Low Flow settings — single-camera 2D fluid installation.

Its root ``Settings`` holds ``setup`` and ``flow``; each root group's files are in
``apps/low_flow/data/settings/<group>/``.
"""

from enum import IntEnum, auto

from modules.settings import Pinned, BaseSettings, Field, Group, Widget
from modules.panel import PanelSettings
from modules.camera import CameraHealthSettings, CameraResolution
from modules.camera.oak4 import Oak4CameraSettings
from modules.recording import ChunkTimerSettings, PlayerSettings, RecorderSettings, Track
from modules import render
from modules.inout import OscSoundSettings, OscReceiverSettings
from modules.tracker import PerCamTrackerSettings
from modules.pose import nodes, pipeline, window
from modules.perception import CropExtractorSettings, PerceptionFrameJoinSettings, ModelType, PersonDetectorSettings, \
    PersonDetectorThresholdSettings, PoseEstimatorSettings, PoseModelSettings, SegmenterSettings, SerialUploaderSettings
from modules.gl import Colormap
from modules.window import WindowManagerSettings, WindowSettings
from modules.video import ScreenRecorderSettings


# ---------------------------------------------------------------------------
#  Pipeline stages
# ---------------------------------------------------------------------------

class Stage(IntEnum):
    RAW =       0
    CLEAN =     auto()
    SMOOTH =    auto()
    LERP =      auto()


# ---------------------------------------------------------------------------
#  OAK4 camera group (1 camera)
# ---------------------------------------------------------------------------

class Oak4Group(BaseSettings):
    num_cams:       Field[int]               = Field(1, access=Field.INIT, visible=False, description="Number of cameras")
    fps:                Field[float]             = Field(60.0, min=1.0, max=120.0, access=Field.INIT, description="Camera frame rate")
    keyframe_interval:  Field[int]               = Field(60, access=Field.INIT, visible=False, description="Keyframe interval in frames")
    color:              Field[bool]              = Field(True, access=Field.INIT, description="Enable color capture")
    resolution:         Field[CameraResolution]  = Field(CameraResolution.P1080, access=Field.INIT, description="Delivered size on USB; the sensor mode follows it")
    sim_enabled:        Field[bool]              = Field(False, access=Field.INIT, description="Enable simulation mode")
    replay:             Field[bool]              = Field(True, access=Field.INIT, description="In -sim, play the recording on the PC; off, feed it to the OAK4")
    model_path:         Field[str]               = Field("data/models", access=Field.INIT, visible=False, description="Model files directory")

    start:              Field[bool]              = Field(False, widget=Widget.button, description="Start recording")
    stop:               Field[bool]              = Field(False, widget=Widget.button, description="Stop recording")
    split:              Field[bool]              = Field(False, widget=Widget.button, description="Split chunk", visible=False)
    split_seconds:      Field[float]             = Field(60, min=1, max=60, widget=Widget.number, description="Split recording into chunks of this length (seconds)")

    _cam_share: list = [fps, color, resolution, model_path]
    cam_0          : Group[Oak4CameraSettings]             = Group(Oak4CameraSettings, share=_cam_share)
    camera_health  : Group[CameraHealthSettings]           = Group(CameraHealthSettings)
    simulator      : Group[PlayerSettings]                 = Group(PlayerSettings, share=[num_cams, fps], defaults={
        "expected_tracks": [Track.VIDEO, Track.TRACKLETS, Track.POSES]})
    uploader       : Group[SerialUploaderSettings] = Group(SerialUploaderSettings)
    control       : Group[ChunkTimerSettings]             = Group(ChunkTimerSettings, share=[start, stop, split, split_seconds])
    recorder       : Group[RecorderSettings]               = Group(RecorderSettings, share=[num_cams, fps, keyframe_interval, start, stop, split])

    @property
    def cameras(self) -> list[Oak4CameraSettings]:
        return [self.cam_0]


# ---------------------------------------------------------------------------
#  InOut group (OSC sound + OSC control)
# ---------------------------------------------------------------------------

class _OscSoundSettings(OscSoundSettings):
    stage: Field[Stage] = Field(Stage.LERP)


class InOutGroup(BaseSettings):
    osc_sound  : Group[_OscSoundSettings]   = Group(_OscSoundSettings)
    osc_control: Group[OscReceiverSettings] = Group(OscReceiverSettings)


# ---------------------------------------------------------------------------
#  Pose feature groups
# ---------------------------------------------------------------------------

class PointFeature(BaseSettings):
    frequency:          Field[float] = Field(30.0, access=Field.INIT)
    output_frequency:   Field[float] = Field(60.0)

    confidence_filter: Group[nodes.DualConfidenceFilterSettings] = Group(nodes.DualConfidenceFilterSettings)
    estimator        : Group[nodes.PointEstimatorSettings]       = Group(nodes.PointEstimatorSettings)
    interpolator     : Group[nodes.DeadReckoningInterpolatorSettings] = Group(nodes.DeadReckoningInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])

class VelocityFeature(BaseSettings):
    extractor   : Group[nodes.AngleVelocityExtractorSettings] = Group(nodes.AngleVelocityExtractorSettings)

class MotionFeature(BaseSettings):
    extractor     : Group[nodes.AngleMotionExtractorSettings]  = Group(nodes.AngleMotionExtractorSettings)
    moving_average: Group[nodes.MovingAverageSmootherSettings] = Group(nodes.MovingAverageSmootherSettings)   # on the frames
    follower      : Group[nodes.SpringFollowerSettings]        = Group(nodes.SpringFollowerSettings)          # on the tick


# ---------------------------------------------------------------------------
#  Pose pipeline group (no similarity — single player)
# ---------------------------------------------------------------------------

class PoseProducerType(IntEnum):
    """Whose poses the app takes."""
    PC =        0       # the PC's pose model
    RECORDED =  1       # the recording's, in replay; live it is the PC's
    CAMERA =    2       # the camera's own pose chain's, in replay the recording's on its tracklets


class PcGroup(BaseSettings):
    """The perception's stages on the PC, in the order they run: their models, their turns and the mask. The camera is
    given none of it."""
    max_players:        Field[int]                  = Field(1, min=1, max=16, access=Field.INIT, visible=False)
    model_type:         Field[ModelType]            = Field(ModelType.TRT, access=Field.INIT, description="Runtime the models run on")
    onnx_path:          Field[str]                  = Field("data/models", access=Field.INIT, visible=False)
    engine_path:        Field[str]                  = Field("data/models", access=Field.INIT, visible=False)
    verbose:            Field[bool]                 = Field(False, access=Field.INIT, description="Report each model's times")

    _model_share: list = [model_type, onnx_path, engine_path, verbose]
    _batch_share: list = [max_players, *_model_share]

    person_detector     : Group[PersonDetectorSettings]     = Group(PersonDetectorSettings, share=_model_share, description="The PC's person detector")
    pose                : Group[PoseEstimatorSettings]      = Group(PoseEstimatorSettings, share=_batch_share, description="The PC's pose model")
    segmentation_crop   : Group[CropExtractorSettings]      = Group(CropExtractorSettings, share=[max_players], description="The mask's crop")
    segmentation        : Group[SegmenterSettings]          = Group(SegmenterSettings, share=_batch_share, description="The mask")


class _PerceptionFrameJoinSettings(PerceptionFrameJoinSettings):
    """The join, whose frames are the pictures with their mask: named after the mask in the panel."""
    avg_fps: Field[int] = Field(0, access=Field.READ, label="Segmentations",
                                description="Frames with or without their mask, the slowest camera: average / 1% low (fps)")
    latency: Field[int] = Field(0, access=Field.READ, pinned=Pinned.LATENCY, label="Segmentations",
                                description="Frame capture to the frame with its mask or without, the worst camera: average / 99th percentile (ms)")


class PerceptionGroup(BaseSettings):
    """The perception pipeline, from the image to the raw pose and the mask, in its order: what it runs by, on the camera
    and on the PC, and what only the PC runs by."""
    max_players:        Field[int]                  = Field(1, min=1, max=16, access=Field.INIT)
    frequency:          Field[float]                = Field(30.0, access=Field.INIT)

    pose_producer:      Field[PoseProducerType]     = Field(PoseProducerType.PC, access=Field.INIT, description="Where the pose pipeline runs: on the PC, on the camera, or the recording's poses in replay")

    person_detector     : Group[PersonDetectorThresholdSettings] = Group(PersonDetectorThresholdSettings, description="The person detector's thresholds")
    tracker             : Group[PerCamTrackerSettings]      = Group(PerCamTrackerSettings)
    pose_crop           : Group[CropExtractorSettings]      = Group(CropExtractorSettings, share=[max_players])
    pose                : Group[PoseModelSettings]          = Group(PoseModelSettings, description="The pose model")
    pc                  : Group[PcGroup]                    = Group(PcGroup, share=[max_players], description="What only the PC runs by")
    perception_frame_join: Group[_PerceptionFrameJoinSettings] = Group(_PerceptionFrameJoinSettings, share=[frequency.as_('fps')])


class PoseGroup(BaseSettings):
    """The processing after the raw pose."""
    frequency:          Field[float]                = Field(30.0, access=Field.INIT)
    output_frequency:   Field[float]                = Field(60.0)

    _feature_share: list = [frequency, output_frequency]

    pose_pipeline  : Group[pipeline.PosePipelineSettings]    = Group(pipeline.PosePipelineSettings, share=[frequency.as_('fps')], pinned=False)
    angle_extractor: Group[nodes.AngleExtractorSettings]     = Group(nodes.AngleExtractorSettings)
    point          : Group[PointFeature]                     = Group(PointFeature, share=_feature_share)
    velocity       : Group[VelocityFeature]                  = Group(VelocityFeature)
    motion         : Group[MotionFeature]                    = Group(MotionFeature)
    window_raw     : Group[window.WindowNodeSettings]        = Group(window.WindowNodeSettings)
    window_clean   : Group[window.WindowNodeSettings]        = Group(window.WindowNodeSettings)
    window_smooth  : Group[window.WindowNodeSettings]        = Group(window.WindowNodeSettings)
    window_lerp    : Group[window.WindowNodeSettings]        = Group(window.WindowNodeSettings)


# ---------------------------------------------------------------------------
#  Render settings
# ---------------------------------------------------------------------------

# Stage-aware subclasses — override Field[int] with Field[Stage] for dropdown UI
class _DataLayerSettings(render.DataLayerSettings):
    stage: Field[Stage] = Field(Stage.SMOOTH)


class PerceptionMonitorPose(IntEnum):
    """The pose stage the perception monitor draws, or off."""
    OFF =       render.POSE_OFF
    RAW =       Stage.RAW
    CLEAN =     Stage.CLEAN
    SMOOTH =    Stage.SMOOTH
    LERP =      Stage.LERP


class _PerceptionMonitorSettings(render.PerceptionMonitorSettings):
    """The perception monitor, without a depth: it shows the color."""
    show:     Field[render.PerceptionMonitorView] = Field(render.PerceptionMonitorView.COLOR, visible=False, saved=False)
    colormap: Field[Colormap] = Field(Colormap.JET, visible=False, saved=False)
    pose:     Field[PerceptionMonitorPose] = Field(PerceptionMonitorPose.RAW, description="The pose stage drawn, or off")


class PerceptionMonitorGroup(BaseSettings):
    """The perception frame's two monitors, what the camera delivered."""
    monitor_0: Group[_PerceptionMonitorSettings] = Group(_PerceptionMonitorSettings, description="The perception's first monitor")
    monitor_1: Group[_PerceptionMonitorSettings] = Group(_PerceptionMonitorSettings, description="The perception's second monitor")


# The view's layer's settings (render/layers/view)
class ViewCropSettings(BaseSettings):
    """ViewCrop, the window the view cuts from the camera image: its center and its height."""
    center_x: Field[float] = Field(0.5, min=0.0, max=1.0, description="The crop's center across the camera image, a share of its width")
    center_y: Field[float] = Field(0.5, min=0.0, max=1.0, description="The crop's center down the camera image, a share of its height")
    height:   Field[float] = Field(1.0, min=0.05, max=2.0, description="The crop's height, a share of the camera image's")


class ViewLayerSettings(render.StageLayerSettings):
    """The view's size and its crop."""
    width:         Field[int]   = Field(448, min=32, max=4096, step=32, description="The view's width (pixels)")
    height:        Field[int]   = Field(800, min=32, max=4096, step=32, description="The view's height (pixels)")
    crop:        Group[ViewCropSettings]      = Group(ViewCropSettings)

    monitor_0:     Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, last=True, description="The view stage's first monitor")
    monitor_1:     Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, last=True, description="The view stage's second monitor")


class _PoseMonitorSettings(render.PoseMonitorSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="The pose stage drawn")
    data:  Group[_DataLayerSettings] = Group(_DataLayerSettings, share=[stage], description="The features over the pose")


class PoseMonitorGroup(BaseSettings):
    """The pose's two monitors, the pose after the pipeline."""
    monitor_0: Group[_PoseMonitorSettings] = Group(_PoseMonitorSettings, description="The pose's first monitor")
    monitor_1: Group[_PoseMonitorSettings] = Group(_PoseMonitorSettings, defaults={'enabled': True, 'viewer': render.Viewer.VIEWER_1}, description="The pose's second monitor")


# Every monitor's settings by their path and the show's switch, in the chain's order, for the viewer panel
MONITORS: list[str] = [
    *(f"{stage}.monitor_{number}" for stage in ("setup.render.perception", "flow.view", "flow.color", "flow.motion", "flow.bridge")
      for number in range(2)),
    "flow.fluid.show", "flow.fluid.monitor_0", "flow.fluid.monitor_1",
    "setup.render.time_series",
    "setup.render.pose.monitor_0", "setup.render.pose.monitor_1",
]


class RenderSettings(BaseSettings):
    """The render's viewers and its monitors beside the flow: the perception, the pose and the timings."""
    freeze_frame: Field[bool]                    = Field(False, description="Hold the last frame and all the monitors show; a changed setting shows on it")
    viewers: Group[render.ViewersSettings]       = Group(render.ViewersSettings, defaults={'monitors': MONITORS}, description="The viewers in the main window and their monitors, from top to bottom")
    perception: Group[PerceptionMonitorGroup]    = Group(PerceptionMonitorGroup)
    pose   : Group[PoseMonitorGroup]             = Group(PoseMonitorGroup)
    # the display
    time_series: Group[render.TimeSeriesLayerSettings] = Group(render.TimeSeriesLayerSettings)
    colors : Group[render.ColorSettings]         = Group(render.ColorSettings)


class WindowsSettings(WindowManagerSettings):
    """The render's window"""
    window_0: Group[WindowSettings]        = Group(WindowSettings)


# ---------------------------------------------------------------------------
#  Root groups
# ---------------------------------------------------------------------------

class SetupSettings(BaseSettings):
    """The machine and the site: the camera, the perception, the pose, the render, the window and the links."""
    max_players:        Field[int]   = Field(1, access=Field.INIT, visible=False)
    num_cams:           Field[int]   = Field(1, access=Field.INIT, visible=False, description="Number of cameras")
    input_fps:          Field[float] = Field(60.0, min=1.0, max=120.0, access=Field.INIT, visible=False, description="Camera frame rate")

    camera   : Group[Oak4Group]      = Group(Oak4Group, share=[num_cams, input_fps.as_('fps')])
    perception: Group[PerceptionGroup] = Group(PerceptionGroup, share=[max_players, input_fps.as_('frequency')])
    pose     : Group[PoseGroup]      = Group(PoseGroup, share=[input_fps.as_('frequency')])
    render: Group[RenderSettings] = Group(RenderSettings)
    windows: Group[WindowsSettings] = Group(WindowsSettings)
    screen_recorder: Group[ScreenRecorderSettings] = Group(ScreenRecorderSettings)
    inout : Group[InOutGroup]     = Group(InOutGroup)
    panel : Group[PanelSettings]  = Group(PanelSettings)


class FlowSettings(BaseSettings):
    """The flow chain, in its order: the view, the color, the motion, the bridge and the fluid."""
    input_fps: Field[float]                      = Field(60.0, min=1.0, max=120.0, access=Field.INIT, visible=False, description="Camera frame rate")
    view   : Group[ViewLayerSettings]            = Group(ViewLayerSettings)
    color  : Group[render.ColorLayerSettings]    = Group(render.ColorLayerSettings)
    motion : Group[render.Motion2DLayerSettings] = Group(render.Motion2DLayerSettings, share=[input_fps.as_('fps')])
    bridge : Group[render.Bridge2DLayerSettings] = Group(render.Bridge2DLayerSettings)
    fluid  : Group[render.Fluid2DLayerSettings]  = Group(render.Fluid2DLayerSettings)


# ---------------------------------------------------------------------------
#  Root settings
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    input_fps: Field[float] = Field(60.0, min=1.0, max=120.0, access=Field.INIT)

    setup: Group[SetupSettings] = Group(SetupSettings, share=[input_fps])
    flow : Group[FlowSettings]  = Group(FlowSettings, share=[input_fps], after="setup.render.perception")     # the chain, in the render panel
