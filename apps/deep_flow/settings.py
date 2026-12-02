"""Deep Flow settings — single-camera 3D volumetric fluid installation.

Its root ``Settings`` holds ``setup`` and ``flow``; each root group's files are in
``apps/deep_flow/data/settings/<group>/``.
"""

from enum import IntEnum, auto

from modules.settings import BaseSettings, Field, Group, Pinned, Widget
from modules.panel import PanelSettings
from modules.camera import CameraHealthSettings, CameraResolution, DepthReadings
from modules.camera.oak4 import DepthSettings, Oak4CameraSettings, OakReadings
from modules.recording import ChunkTimerSettings, PlayerSettings, RecorderSettings, Track
from modules import render
from modules.inout import OscSoundSettings, OscReceiverSettings
from modules.tracker import PerCamTrackerSettings
from modules.pose import nodes, pipeline, window
from modules.perception import CropExtractorSettings, PerceptionFrameJoinSettings, \
    PersonDetectorThresholdSettings, PoseModelSettings, SerialUploaderSettings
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

class _DepthCameraReadings(DepthReadings, OakReadings):
    """An OAK's readings and its depth's."""


class DeepFlowCameraSettings(Oak4CameraSettings):
    """deep_flow's OAK4: an OAK4's settings and its Neural Depth."""
    depth: Group[DepthSettings] = Group(DepthSettings)

    readings: Group[_DepthCameraReadings] = Group(_DepthCameraReadings)


class Oak4Group(BaseSettings):
    num_cams:       Field[int]               = Field(1, access=Field.INIT, visible=False, description="Number of cameras")
    fps:                Field[float]             = Field(60.0, min=1.0, max=120.0, access=Field.INIT, description="Camera frame rate")
    keyframe_interval:  Field[int]               = Field(60, access=Field.INIT, visible=False, description="Keyframe interval in frames, the same for color and depth")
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
    cam_0          : Group[DeepFlowCameraSettings]         = Group(DeepFlowCameraSettings, share=_cam_share)
    camera_health  : Group[CameraHealthSettings]           = Group(CameraHealthSettings)
    simulator      : Group[PlayerSettings]                 = Group(PlayerSettings, share=[num_cams, fps], defaults={
        "expected_tracks": [Track.VIDEO, Track.DEPTH, Track.CONFIDENCE, Track.TRACKLETS, Track.POSES]})
    uploader       : Group[SerialUploaderSettings] = Group(SerialUploaderSettings)
    control       : Group[ChunkTimerSettings]             = Group(ChunkTimerSettings, share=[start, stop, split, split_seconds])
    recorder       : Group[RecorderSettings]               = Group(RecorderSettings, share=[num_cams, fps, keyframe_interval, start, stop, split])

    @property
    def cameras(self) -> list[DeepFlowCameraSettings]:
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

class PerceptionGroup(BaseSettings):
    """The perception pipeline, from the image to the raw pose, in its order."""
    max_players:        Field[int]                  = Field(1, min=1, max=16, access=Field.INIT)

    person_detector     : Group[PersonDetectorThresholdSettings] = Group(PersonDetectorThresholdSettings, description="The thresholds of the camera's person detector")
    tracker             : Group[PerCamTrackerSettings]      = Group(PerCamTrackerSettings)
    pose_crop           : Group[CropExtractorSettings]      = Group(CropExtractorSettings, share=[max_players])
    pose                : Group[PoseModelSettings]          = Group(PoseModelSettings, description="The camera's pose model")
    perception_frame_join: Group[PerceptionFrameJoinSettings] = Group(PerceptionFrameJoinSettings)


class PoseGroup(BaseSettings):
    """The processing after the raw pose."""
    frequency:          Field[float]                = Field(30.0, access=Field.INIT)
    output_frequency:   Field[float]                = Field(60.0)

    _feature_share: list = [frequency, output_frequency]

    pose_pipeline  : Group[pipeline.PosePipelineSettings]    = Group(pipeline.PosePipelineSettings)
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


# The view's layer's settings (render/layers/view)
class ViewCropSettings(BaseSettings):
    """ViewCrop, the box the view crops in 3D: its sides on the camera image, its center and its height; its front
    and back, the player's depth range."""
    center_x: Field[float] = Field(0.5, min=0.0, max=1.0, description="The crop's center across the camera image, a share of its width")
    center_y: Field[float] = Field(0.5, min=0.0, max=1.0, description="The crop's center down the camera image, a share of its height")
    height:   Field[float] = Field(1.0, min=0.05, max=2.0, description="The crop's height, a share of the camera image's")
    near:     Field[float] = Field(0.5, min=0.1, max=12.0, step=0.05, newline=True, description="The box's front, the nearest depth that is the player (m)")
    far:      Field[float] = Field(4.0, min=0.1, max=12.0, step=0.05, description="The box's back, the farthest depth that is the player (m)")


class ViewMaskSettings(BaseSettings):
    """ViewMask, where: the guided filter that moves the crop's depth's edge onto the image's."""
    guided_radius: Field[float] = Field(2.0, min=0.0, max=8.0, step=0.25, description="How far the image moves the mask's edge to its own, in depth pixels; 0 = off")
    edge_contrast: Field[float] = Field(0.03, min=0.001, max=0.3, step=0.001, description="The image's brightness spread (0 to 1) above which the mask's edge follows the image's")


class ViewLayerSettings(render.StageLayerSettings):
    """The view's size; its crop and mask in their panels, in the order the view runs them; the depth, after the
    mask, has no settings."""
    width:         Field[int]   = Field(448, min=32, max=4096, step=32, description="The view's width (pixels)")
    height:        Field[int]   = Field(800, min=32, max=4096, step=32, description="The view's height (pixels)")
    crop:        Group[ViewCropSettings]      = Group(ViewCropSettings)
    mask:        Group[ViewMaskSettings]      = Group(ViewMaskSettings, description="The player's mask: the crop's depth, its edge guided onto the image's")


class PerceptionMonitorPose(IntEnum):
    """The pose stage the perception monitor draws, or off."""
    OFF =       render.POSE_OFF
    RAW =       Stage.RAW
    CLEAN =     Stage.CLEAN
    SMOOTH =    Stage.SMOOTH
    LERP =      Stage.LERP


class _PerceptionMonitorSettings(render.PerceptionMonitorSettings):
    pose: Field[PerceptionMonitorPose] = Field(PerceptionMonitorPose.RAW, description="The pose stage drawn, or off")


class _PoseMonitorSettings(render.PoseMonitorSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="The pose stage drawn")
    data:  Group[_DataLayerSettings] = Group(_DataLayerSettings, share=[stage], description="The features over the pose")


class Monitor(IntEnum):
    """The monitors, in the chain's order: the perception's, each flow stage's two, the show (the fluid's picture), the
    timings and the pose's. Each one's settings are `MonitorsSettings`' group of its name in lower case; the show has none."""
    PERCEPTION_0 =  0
    PERCEPTION_1 =  auto()
    VIEW_0 =        auto()
    VIEW_1 =        auto()
    COLOR_0 =       auto()
    COLOR_1 =       auto()
    MOTION_0 =      auto()
    MOTION_1 =      auto()
    BRIDGE_0 =      auto()
    BRIDGE_1 =      auto()
    SHOW =          auto()
    FLUID_0 =       auto()
    FLUID_1 =       auto()
    TIME_SERIES =   auto()
    POSE_0 =        auto()
    POSE_1 =        auto()


class MonitorsSettings(BaseSettings):
    """Each monitor's settings, named after it (`Monitor`), in the chain's order."""
    perception_0: Group[_PerceptionMonitorSettings]    = Group(_PerceptionMonitorSettings, description="The perception's first monitor, what the camera delivered")
    perception_1: Group[_PerceptionMonitorSettings]    = Group(_PerceptionMonitorSettings, description="The perception's second monitor, what the camera delivered")
    view_0:       Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The view stage's first monitor")
    view_1:       Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The view stage's second monitor")
    color_0:      Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The color stage's first monitor")
    color_1:      Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The color stage's second monitor")
    motion_0:     Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The motion stage's first monitor")
    motion_1:     Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The motion stage's second monitor")
    bridge_0:     Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The bridge stage's first monitor")
    bridge_1:     Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The bridge stage's second monitor")
    fluid_0:      Group[render.Monitor3DLayerSettings] = Group(render.Monitor3DLayerSettings, description="The fluid stage's first monitor")
    fluid_1:      Group[render.Monitor3DLayerSettings] = Group(render.Monitor3DLayerSettings, description="The fluid stage's second monitor")
    time_series:  Group[render.TimeSeriesLayerSettings] = Group(render.TimeSeriesLayerSettings, description="The timings over time")
    pose_0:       Group[_PoseMonitorSettings]          = Group(_PoseMonitorSettings, description="The pose's first monitor, the pose after the pipeline")
    pose_1:       Group[_PoseMonitorSettings]          = Group(_PoseMonitorSettings, description="The pose's second monitor, the pose after the pipeline")


class ViewportsSettings(render.ViewportsSettings):
    """The viewports side by side in the main window, each a list of its monitors, the bottom layer first; viewport 0 is the
    output."""
    viewport_0: Field[list[Monitor]] = Field([Monitor.SHOW], widget=Widget.layer_list, label="Viewport 0 · output", description="The output's monitors, the bottom layer first")
    viewport_1: Field[list[Monitor]] = Field([Monitor.POSE_1], widget=Widget.layer_list, description="Viewport 1's monitors, the bottom layer first")
    viewport_2: Field[list[Monitor]] = Field([], element=Monitor, widget=Widget.layer_list, description="Viewport 2's monitors, the bottom layer first")
    viewport_3: Field[list[Monitor]] = Field([], element=Monitor, widget=Widget.layer_list, description="Viewport 3's monitors, the bottom layer first")


class DeepFlowWindowManagerSettings(WindowManagerSettings):
    """The render's windows: window 0 the operator's, window 1 the output's"""
    latency: Field[float] = Field(float('nan'), access=Field.READ, pinned=Pinned.MAIN, label="RGB-D", description="Capture of an image and its depth to the swap that first shows them, average (ms)")
    window_0: Group[WindowSettings]        = Group(WindowSettings)
    window_1: Group[WindowSettings]        = Group(WindowSettings, defaults={'enabled': False})     # the output's, off


class RenderSettings(BaseSettings):
    """The render: the freeze, the viewports, the colors, the monitors, whose cards open in the viewports' lists, the
    recorder of the output and the window."""
    freeze_frame: Field[bool]                    = Field(False, description="Hold the last frame and all the monitors show; a changed setting shows on it")
    viewports: Group[ViewportsSettings]          = Group(ViewportsSettings, description="The viewports in the main window, each a list of its monitors, the bottom layer first")
    colors : Group[render.ColorSettings]         = Group(render.ColorSettings)
    monitors: Group[MonitorsSettings]            = Group(MonitorsSettings, layers=True)
    recorder: Group[ScreenRecorderSettings]      = Group(ScreenRecorderSettings, description="The screen recorder: records the output")
    window  : Group[DeepFlowWindowManagerSettings] = Group(DeepFlowWindowManagerSettings)


class FlowSettings(BaseSettings):
    """The flow chain, in its order: the view, the color, the motion, the bridge and the fluid."""
    input_fps: Field[float]                      = Field(60.0, min=1.0, max=120.0, access=Field.INIT, visible=False, description="Camera frame rate")
    view   : Group[ViewLayerSettings]            = Group(ViewLayerSettings)
    color  : Group[render.ColorLayerSettings]    = Group(render.ColorLayerSettings)
    motion : Group[render.Motion3DLayerSettings] = Group(render.Motion3DLayerSettings, share=[input_fps.as_('fps')])
    bridge : Group[render.Bridge3DLayerSettings] = Group(render.Bridge3DLayerSettings)
    fluid  : Group[render.Fluid3DLayerSettings]  = Group(render.Fluid3DLayerSettings)


# ---------------------------------------------------------------------------
#  Root settings
# ---------------------------------------------------------------------------

class SetupSettings(BaseSettings):
    """The machine and the site: the camera, the perception, the pose, the flow, the render with its windows and the links."""
    max_players:        Field[int]   = Field(1, access=Field.INIT, visible=False)
    num_cams:           Field[int]   = Field(1, access=Field.INIT, visible=False, description="Number of cameras")
    input_fps:          Field[float] = Field(60.0, min=1.0, max=120.0, access=Field.INIT, visible=False, description="Camera frame rate")

    camera   : Group[Oak4Group]      = Group(Oak4Group, share=[num_cams, input_fps.as_('fps')])
    perception: Group[PerceptionGroup] = Group(PerceptionGroup, share=[max_players])
    pose     : Group[PoseGroup]      = Group(PoseGroup, share=[input_fps.as_('frequency')])
    flow  : Group[FlowSettings]   = Group(FlowSettings, share=[input_fps], files=True)      # the chain, in files of its own
    render: Group[RenderSettings] = Group(RenderSettings)
    inout : Group[InOutGroup]     = Group(InOutGroup)
    panel : Group[PanelSettings]  = Group(PanelSettings)


class Settings(BaseSettings):
    setup: Group[SetupSettings] = Group(SetupSettings)
