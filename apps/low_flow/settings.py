"""Low Flow settings — single-camera 2D fluid installation.

Its root ``Settings`` holds ``setup`` and ``flow``; each root group's files are in
``apps/low_flow/data/settings/<group>/``.
"""

from enum import IntEnum, auto

from modules.settings import Pinned, BaseSettings, Field, Group, Widget
from modules.utils import Color
from modules.panel import PanelSettings
from modules.camera import CameraHealthSettings, CameraResolution, CameraSettings, ImuSettings, StreamSettings
from modules.camera.oak4 import CameraPersonDetectorSettings, CameraPoseCropSettings, Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings
from modules.recording import PlayerSettings, RecorderSettings
from modules import render
from modules.inout import OscSoundSettings
from modules.pose import nodes, pipeline
from modules.pose.window import WindowNodeSettings
from modules.perception import PerceptionFrameJoinSettings, PerceptionHealthSettings, Runtime, PersonDetectorSettings, \
    PlayerSelectorSettings, PoseDetectorSettings, PersonSegmenterSettings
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

class LowFlowCameraSettings(CameraSettings):
    """low_flow's OAK4: its status, its device, its IMU, its sensor and its reprojection."""
    device: Group[Oak4DeviceSettings] = Group(Oak4DeviceSettings, description="The OAK4 to open, its link, load and temperature")
    imu:    Group[ImuSettings]        = Group(ImuSettings, description="The camera's IMU: its mount")
    sensor: Group[Oak4SensorSettings] = Group(Oak4SensorSettings, defaults={"resolution": CameraResolution.P1080},
                                            description="The color sensor: its frame size, exposure, white balance and image")
    reprojection: Group[Oak4ReprojectionSettings] = Group(Oak4ReprojectionSettings, description="How the color frame is straightened")


class Oak4Group(BaseSettings):
    sim_enabled:        Field[bool]              = Field(False, access=Field.INIT, saved=False, description="Enable simulation mode")
    replay:             Field[bool]              = Field(True, access=Field.INIT, description="In -sim, play the recording on the PC; off, feed it to the OAK4")

    camera_health  : Group[CameraHealthSettings]           = Group(CameraHealthSettings, description="Whether the camera runs as set")
    cam_0          : Group[LowFlowCameraSettings] = Group(LowFlowCameraSettings,
                                                                   description="The OAK4: its orientation, image and connection")
    simulator      : Group[PlayerSettings]                 = Group(PlayerSettings, description="-sim: the recording played in the camera's place")
    recorder       : Group[RecorderSettings]               = Group(RecorderSettings, defaults={"keyframe_interval": 60},
                                                                   description="Records the camera's frames, tracklets and poses in chunks")

    @property
    def cameras(self) -> list[LowFlowCameraSettings]:
        return [self.cam_0]


# ---------------------------------------------------------------------------
#  InOut group (OSC sound)
# ---------------------------------------------------------------------------

class _OscSoundSettings(OscSoundSettings):
    stage: Field[Stage] = Field(Stage.LERP)


class InOutGroup(BaseSettings):
    osc_sound  : Group[_OscSoundSettings]   = Group(_OscSoundSettings)


# ---------------------------------------------------------------------------
#  Pose stages (pose/pipeline.py), each its steps' settings in the order they run, then its window
# ---------------------------------------------------------------------------

class RawStageSettings(BaseSettings):
    """The raw stage: the poses as perception hands them."""
    window            : Group[WindowNodeSettings]                = Group(WindowNodeSettings)


class CleanStageSettings(BaseSettings):
    """The clean stage: the points' confidence filter, then the angles' velocities between frames."""
    confidence_filter : Group[nodes.DualConfidenceFilterSettings]   = Group(nodes.DualConfidenceFilterSettings)
    velocity_extractor: Group[nodes.AngleVelocityExtractorSettings] = Group(nodes.AngleVelocityExtractorSettings)
    window            : Group[WindowNodeSettings]                = Group(WindowNodeSettings)


class SmoothStageSettings(BaseSettings):
    """The smooth stage: the points' estimator, then the motion and its moving average over the frames."""
    point_estimator   : Group[nodes.PointEstimatorSettings]         = Group(nodes.PointEstimatorSettings)
    motion_extractor  : Group[nodes.AngleMotionExtractorSettings]   = Group(nodes.AngleMotionExtractorSettings)
    moving_average    : Group[nodes.MovingAverageSmootherSettings]  = Group(nodes.MovingAverageSmootherSettings)
    window            : Group[WindowNodeSettings]                = Group(WindowNodeSettings)


class LerpStageSettings(BaseSettings):
    """The lerp stage, on the tick: the points' interpolator, then the motion's spring follower; its motion extractor
    is the smooth stage's."""
    interpolator      : Group[nodes.DeadReckoningInterpolatorSettings] = Group(nodes.DeadReckoningInterpolatorSettings)
    spring_follower   : Group[nodes.SpringFollowerSettings]         = Group(nodes.SpringFollowerSettings)
    window            : Group[WindowNodeSettings]                = Group(WindowNodeSettings)


# ---------------------------------------------------------------------------
#  Pose pipeline group (no similarity — single player)
# ---------------------------------------------------------------------------

class PerceptionDevice(IntEnum):
    """Where the perception runs."""
    PC =        0       # the PC's detector, OC-SORT, player selector, pose model and RVM
    CAMERA =    1       # the camera's pipeline: its players, poses and masks; in replay the recording's


class CameraPerceptionSettings(BaseSettings):
    """`CameraPerception`, in its order: the camera's person detector and pose crop, then the readout of the players,
    poses and masks it takes onto the PC."""
    person_detector: Group[CameraPersonDetectorSettings] = Group(CameraPersonDetectorSettings, description="The camera's person detector")
    pose_crop      : Group[CameraPoseCropSettings]       = Group(CameraPoseCropSettings, description="The camera's pose crop")
    players        : Group[StreamSettings]               = Group(StreamSettings, description="The players' rate and latency")
    poses          : Group[StreamSettings]               = Group(StreamSettings, description="The pose sets' rate and latency")
    masks          : Group[StreamSettings]               = Group(StreamSettings, description="The masks' rate and latency")


class PcPerceptionSettings(BaseSettings):
    """`PcPerception`, in its order: what its models run on, the person detector, the player selector, the pose model and the
    mask, each with its run and its readout."""
    runtime:            Field[Runtime]              = Field(Runtime.TRT, access=Field.INIT, description="Runtime the PC's models run on")
    onnx_path:          Field[str]                  = Field("data/models", access=Field.INIT, visible=False)
    engine_path:        Field[str]                  = Field("data/models", access=Field.INIT, visible=False)
    verbose:            Field[bool]                 = Field(False, access=Field.INIT, description="Report each PC model's times")

    _model_share: list = [runtime.as_('runner.runtime'), onnx_path.as_('runner.onnx_path'), engine_path.as_('runner.engine_path'),
                          verbose.as_('runner.verbose')]

    person_detector        : Group[PersonDetectorSettings]       = Group(PersonDetectorSettings, share=_model_share, description="The PC's person detector")
    player_selector        : Group[PlayerSelectorSettings]       = Group(PlayerSelectorSettings, description="The PC's player selector")
    pose_detector          : Group[PoseDetectorSettings]         = Group(PoseDetectorSettings, share=_model_share, description="The PC's pose model")
    person_segmenter       : Group[PersonSegmenterSettings]      = Group(PersonSegmenterSettings, share=_model_share, description="The PC's mask")


class PerceptionGroup(BaseSettings):
    """The perception, from the image to the raw pose and the mask: where it runs, the camera's pipeline, the PC's,
    and the perception frame join; the pipeline not chosen is greyed."""
    device:             Field[PerceptionDevice]     = Field(PerceptionDevice.PC, access=Field.INIT, description="Where the perception runs")

    camera               : Group[CameraPerceptionSettings]    = Group(CameraPerceptionSettings, description="The perception on the camera")
    pc                   : Group[PcPerceptionSettings]        = Group(PcPerceptionSettings, description="The perception on the PC")
    perception_frame_join: Group[PerceptionFrameJoinSettings] = Group(PerceptionFrameJoinSettings, description="The perception frames' rate and latency")
    perception_health    : Group[PerceptionHealthSettings]    = Group(PerceptionHealthSettings, description="Whether perception keeps up with the cameras")


class PoseGroup(BaseSettings):
    """The processing after the raw pose, by stage in the order they run."""
    output_frequency:   Field[float]                = Field(60.0)

    pose_pipeline  : Group[pipeline.PosePipelineSettings]    = Group(pipeline.PosePipelineSettings)
    raw            : Group[RawStageSettings]                 = Group(RawStageSettings)
    clean          : Group[CleanStageSettings]               = Group(CleanStageSettings)
    smooth         : Group[SmoothStageSettings]              = Group(SmoothStageSettings)
    lerp           : Group[LerpStageSettings]                = Group(LerpStageSettings, share=[output_frequency.as_('interpolator.output_frequency')])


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
    view:     Field[render.PerceptionMonitorView] = Field(render.PerceptionMonitorView.COLOR, visible=False, saved=False)
    colormap: Field[Colormap] = Field(Colormap.JET, visible=False, saved=False)
    pose:     Field[PerceptionMonitorPose] = Field(PerceptionMonitorPose.RAW, description="The pose stage drawn, or off")


# The view's layer's settings (render/layers/view)
class ViewCropSettings(BaseSettings):
    """ViewCrop, the window the view cuts from the camera image: its center and its height."""
    center_x: Field[float] = Field(0.5, min=0.0, max=1.0, description="The crop's center across the camera image, a share of its width")
    center_y: Field[float] = Field(0.5, min=0.0, max=1.0, description="The crop's center down the camera image, a share of its height")
    height:   Field[float] = Field(1.0, min=0.05, max=2.0, description="The crop's height, a share of the camera image's")


class ViewMaskSettings(BaseSettings):
    """ViewMask, where: the guided filter that moves the camera's mask's edge onto the image's."""
    guided_radius: Field[float] = Field(8.0, min=0.0, max=32.0, step=1.0, description="How far the image moves the mask's edge to its own, in view pixels; 0 = off")
    edge_contrast: Field[float] = Field(0.03, min=0.001, max=0.3, step=0.001, description="The image's brightness spread (0 to 1) above which the mask's edge follows the image's")


class ViewLayerSettings(render.StageLayerSettings):
    """The view's size; its crop and mask in their panels, in the order the view runs them."""
    width:         Field[int]   = Field(448, min=32, max=4096, step=32, description="The view's width (pixels)")
    height:        Field[int]   = Field(800, min=32, max=4096, step=32, description="The view's height (pixels)")
    crop:        Group[ViewCropSettings]      = Group(ViewCropSettings)
    mask:        Group[ViewMaskSettings]      = Group(ViewMaskSettings, description="The player's mask: the camera's, its edge guided onto the image's")


class _PoseMonitorSettings(render.PoseMonitorSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="The pose stage drawn")
    data:  Group[_DataLayerSettings] = Group(_DataLayerSettings, share=[stage], description="The features over the pose")


class Monitor(IntEnum):
    """The monitors, in the chain's order: the perception's, each flow stage's two, the final picture (the fluid's), the
    timings and the pose's. Each one's settings are `MonitorsSettings`' group of its name in lower case; the final picture
    has none."""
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
    FINAL =         auto()
    FLUID_0 =       auto()
    FLUID_1 =       auto()
    TIME_SERIES =   auto()
    POSE_0 =        auto()
    POSE_1 =        auto()

    @property
    def kind(self) -> render.MonitorKind | None:
        """The kind it is a slot of; None for a monitor of its own."""
        return _MONITOR_KINDS.get(self)


_MONITOR_KINDS: dict[Monitor, render.MonitorKind] = {
    Monitor.PERCEPTION_0: render.MonitorKind.PERCEPTION, Monitor.PERCEPTION_1: render.MonitorKind.PERCEPTION,
    Monitor.VIEW_0: render.MonitorKind.VIEW, Monitor.VIEW_1: render.MonitorKind.VIEW,
    Monitor.COLOR_0: render.MonitorKind.COLOR, Monitor.COLOR_1: render.MonitorKind.COLOR,
    Monitor.MOTION_0: render.MonitorKind.MOTION, Monitor.MOTION_1: render.MonitorKind.MOTION,
    Monitor.BRIDGE_0: render.MonitorKind.BRIDGE, Monitor.BRIDGE_1: render.MonitorKind.BRIDGE,
    Monitor.FLUID_0: render.MonitorKind.FLUID, Monitor.FLUID_1: render.MonitorKind.FLUID,
    Monitor.POSE_0: render.MonitorKind.POSE, Monitor.POSE_1: render.MonitorKind.POSE,
}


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
    fluid_0:      Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The fluid stage's first monitor")
    fluid_1:      Group[render.Monitor2DLayerSettings] = Group(render.Monitor2DLayerSettings, description="The fluid stage's second monitor")
    time_series:  Group[render.TimeSeriesLayerSettings] = Group(render.TimeSeriesLayerSettings, description="The timings over time")
    pose_0:       Group[_PoseMonitorSettings]          = Group(_PoseMonitorSettings, description="The pose's first monitor, the pose after the pipeline")
    pose_1:       Group[_PoseMonitorSettings]          = Group(_PoseMonitorSettings, description="The pose's second monitor, the pose after the pipeline")


class ViewportsSettings(render.ViewportsSettings):
    """The viewports side by side in the main window, each a list of its monitors, the bottom layer first; viewport 0 is the
    output."""
    viewport_0: Field[list[Monitor]] = Field([Monitor.FINAL], widget=Widget.layer_list, label="Viewport 0 · output", description="The output's monitors, the bottom layer first")
    viewport_1: Field[list[Monitor]] = Field([Monitor.POSE_1], widget=Widget.layer_list, description="Viewport 1's monitors, the bottom layer first")
    viewport_2: Field[list[Monitor]] = Field([], element=Monitor, widget=Widget.layer_list, description="Viewport 2's monitors, the bottom layer first")
    viewport_3: Field[list[Monitor]] = Field([], element=Monitor, widget=Widget.layer_list, description="Viewport 3's monitors, the bottom layer first")


class LowFlowWindowManagerSettings(WindowManagerSettings):
    """The render's window"""
    latency: Field[float] = Field(float('nan'), access=Field.DISPLAY, pinned=Pinned.MAIN, label="Segmentations", description="Capture of an image to the swap that first shows it with its mask, average (ms)")
    operator_background: Field[Color] = Field(Color(0.0, 0.0, 0.0), widget=Widget.color, description="The color behind the monitors in the operator window")
    window_0: Group[WindowSettings]        = Group(WindowSettings)


class RenderSettings(BaseSettings):
    """The render: the freeze, the viewports, the colors, the monitors, whose cards open in the viewports' lists, the
    recorder of the output and the window."""
    freeze_frame: Field[bool]                    = Field(False, description="Hold the last frame and all the monitors show; a changed setting shows on it")
    viewports: Group[ViewportsSettings]          = Group(ViewportsSettings, description="The viewports in the main window, each a list of its monitors, the bottom layer first")
    colors : Group[render.ColorSettings]         = Group(render.ColorSettings)
    monitors: Group[MonitorsSettings]            = Group(MonitorsSettings, layers=True)
    recorder: Group[ScreenRecorderSettings]      = Group(ScreenRecorderSettings, description="The screen recorder: records the output")
    window  : Group[LowFlowWindowManagerSettings] = Group(LowFlowWindowManagerSettings)


class FlowSettings(BaseSettings):
    """The flow chain, in its order: the view, the color, the motion, the bridge and the fluid; the LUT the final
    picture is drawn through."""
    view   : Group[ViewLayerSettings]            = Group(ViewLayerSettings)
    color  : Group[render.ColorLayerSettings]    = Group(render.ColorLayerSettings)
    motion : Group[render.Motion2DLayerSettings] = Group(render.Motion2DLayerSettings)
    bridge : Group[render.Bridge2DLayerSettings] = Group(render.Bridge2DLayerSettings)
    fluid  : Group[render.Fluid2DLayerSettings]  = Group(render.Fluid2DLayerSettings)
    lut    : Group[render.LutSettings]           = Group(render.LutSettings, description="The LUT the final picture, the fluid's, is drawn through")


# ---------------------------------------------------------------------------
#  Root settings
# ---------------------------------------------------------------------------

class SetupSettings(BaseSettings):
    """The machine and the site: the camera, the perception, the pose, the flow, the render with its window and the links."""
    max_players:        Field[int]   = Field(1, access=Field.INIT, visible=False)
    num_cams:           Field[int]   = Field(1, access=Field.INIT, visible=False, description="Number of cameras")
    input_fps:          Field[float] = Field(60.0, min=1.0, max=120.0, access=Field.INIT, visible=False, description="Camera frame rate")

    camera   : Group[Oak4Group]      = Group(Oak4Group, share=[input_fps.as_('cam_0.requested_fps'), input_fps.as_('simulator.fps'), input_fps.as_('recorder.fps')])
    perception: Group[PerceptionGroup] = Group(PerceptionGroup)
    pose     : Group[PoseGroup]      = Group(PoseGroup, share=[input_fps.as_('lerp.interpolator.input_frequency')])
    flow  : Group[FlowSettings]   = Group(FlowSettings, share=[input_fps.as_('motion.fps')], files=True)      # the chain, in files of its own
    render: Group[RenderSettings] = Group(RenderSettings)
    inout : Group[InOutGroup]     = Group(InOutGroup)
    panel : Group[PanelSettings]  = Group(PanelSettings)


class Settings(BaseSettings):
    setup: Group[SetupSettings] = Group(SetupSettings)
