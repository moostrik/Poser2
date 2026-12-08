"""White Space settings — 3-camera panoramic installation with circular LED output.

Its root ``Settings`` holds ``setup``, whose files are in ``apps/white_space/data/settings/setup/``.
"""

from enum import IntEnum, auto

from modules.settings import BaseSettings, Field, Group, Pinned, Widget
from modules.panel import PanelSettings
from modules.camera import CameraHealthSettings, CameraResolution, CameraSettings, ImuSettings
from modules.camera.oakd import CameraPersonDetectorSettings, IrLightSettings, OakDeviceSettings, OakReprojectionSettings, \
    OakSensorSettings, WarpSettings
from modules.recording import ChunkSettings, PlayerSettings, RecorderSettings
from modules import render
from modules.inout import OscSoundSettings, OscReceiverSettings
from modules.tracker import PanoramicTrackerSettings
from modules.pose import nodes, pipeline, trackers, window, analytics
from modules.perception import BoxPredictorSettings, CameraSyncSettings, PerceptionHealthSettings, Runtime, PoseDetectorSettings
from modules.utils import Color
from modules.window import WindowManagerSettings, WindowSettings
from .light import LightSettings, PoseInstrumentSettings
from .inout import OscLightSenderSettings, UdpLightReceiverSettings
from .pose import HitSyncSettings, NeutralWeightSettings
from .statemachine import StateMachineSettings
from .tracker_journal import TrackerJournalSettings


# ---------------------------------------------------------------------------
#  Pipeline stages
# ---------------------------------------------------------------------------

class Stage(IntEnum):
    RAW     = 0
    CLEAN   = auto()
    SMOOTH  = auto()
    PREDICT = auto()
    LERP    = auto()


class CameraView(IntEnum):
    """Which of the two camera-derived rows the window shows.

    They show the same pixels in two projections — the frames as each camera delivers them, and
    all four stitched into one 360° strip at the rig center — so which one you want depends on
    what you are doing: aiming a camera, or reading the calibration. Hiding one gives its height
    to the other and skips its compositing entirely.
    """
    BOTH     = 0
    CAMERAS  = auto()   # the four delivered frames only
    PANORAMA = auto()   # the 360° strip only


class Layout(IntEnum):
    """What the window shows: the cameras' rows, or three poses large."""
    CAMERA = 0          # the camera rows (per camera_view), the projection and the pose row
    POSE   = auto()     # the three longest-present poses side by side, the projection under them


# ---------------------------------------------------------------------------
#  Layers enum
# ---------------------------------------------------------------------------

class Layers(IntEnum):
    # source layers
    cam_image    = 0
    cam_crop     = auto()
    # composite
    tracker      = auto()
    cam_readings = auto()   # each camera's frame rate, tilt and roll error, over its own view
    pose         = auto()
    dummy_pose   = auto()   # the dummy's skeleton at LERP, no crop; the pose row's last column
    # WS visualization
    cam_panorama = auto()   # the 360° calibration strip: the stitch with the tracker data over it
    light_simulation      = auto()   # the projection (fixture in projection mode)
    beam_light_simulation = auto()   # the bar's four lights (fixture in beam mode); shares light_simulation's row
    azimuth_overlay       = auto()   # eye and bbox azimuth lines, over whichever of the two is shown
    pose_figures          = auto()   # each pose's figure at its azimuth, over the same
    # data
    data_W       = auto()
    data_F       = auto()
    data_time    = auto()
    data_playhead_W = auto()
    data_playhead_F = auto()


# ---------------------------------------------------------------------------
#  Oak camera group (3 panoramic cameras)
# ---------------------------------------------------------------------------

class WhiteSpaceCameraSettings(CameraSettings):
    """One of white_space's mono OAK-Ds: its status, its device, its IMU, its mono sensor, its IR lights, its
    reprojection and its device warp's calibration."""
    device: Group[OakDeviceSettings] = Group(OakDeviceSettings, description="The OAK-D to open, its link, load and temperature")
    imu: Group[ImuSettings] = Group(ImuSettings, description="The camera's IMU: its mount")
    sensor: Group[OakSensorSettings] = Group(OakSensorSettings, description="The mono sensor: its mode and exposure")
    ir_lights: Group[IrLightSettings] = Group(IrLightSettings, description="The device's IR lights")
    reprojection: Group[OakReprojectionSettings] = Group(OakReprojectionSettings, description="How the frame is straightened")
    warp: Group[WarpSettings] = Group(WarpSettings)


class OakGroup(BaseSettings):
    resolution        : Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Sensor mode, all four cameras. P800 is the full readout, P720 a vertical crop")
    sim_enabled       : Field[bool]            = Field(False, access=Field.INIT, description="Enable simulation mode")
    replay            : Field[bool]            = Field(False, access=Field.INIT, description="Play on the host without an OAK device: the recording's tracklets")
    flood_light    : Field[float]           = Field(0.8, min=0.0, max=1.0, widget=Widget.slider, description="IR flood light")
    frame_height      : Field[int]             = Field(0, min=0, step=16, access=Field.INIT, description="Rows of all four frames (px); 0 = the sensor mode's rows")
    auto_exposure    : Field[bool]            = Field(True, description="Auto exposure, all four cameras")

    straighten        : Field[bool]            = Field(False, widget=Widget.button, description="Straighten every camera: each warp rebuilt from its IMU reading (reopens them)")

    _cam_share: list = [resolution.as_('sensor.resolution'), flood_light.as_('ir_lights.flood_light'),
                        frame_height.as_('reprojection.frame_height'),
                        auto_exposure.as_('sensor.exposure.auto_exposure')]

    cam_0     : Group[WhiteSpaceCameraSettings]     = Group(WhiteSpaceCameraSettings, share=_cam_share)
    cam_1     : Group[WhiteSpaceCameraSettings]     = Group(WhiteSpaceCameraSettings, share=_cam_share)
    cam_2     : Group[WhiteSpaceCameraSettings]     = Group(WhiteSpaceCameraSettings, share=_cam_share)
    cam_3     : Group[WhiteSpaceCameraSettings]     = Group(WhiteSpaceCameraSettings, share=_cam_share)
    camera_health: Group[CameraHealthSettings]   = Group(CameraHealthSettings)
    simulator : Group[PlayerSettings]         = Group(PlayerSettings)
    camera_person_detector  : Group[CameraPersonDetectorSettings] = Group(CameraPersonDetectorSettings, description="The camera's person detector")
    frame_sync: Group[CameraSyncSettings]         = Group(CameraSyncSettings)
    tracklet_sync: Group[CameraSyncSettings]      = Group(CameraSyncSettings)

    @property
    def cameras(self) -> list[WhiteSpaceCameraSettings]:
        return [self.cam_0, self.cam_1, self.cam_2, self.cam_3]


# ---------------------------------------------------------------------------
#  InOut group (OSC only — no ArtNet, light output via WSPipeline UDP)
# ---------------------------------------------------------------------------

class _OscSoundSettings(OscSoundSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="Pipeline stage to read poses from")
    volume: Field[float] = Field(1.0, min=0.0, max=1.0, step=0.01, block=True, pinned=Pinned.MAIN, description="Main sound volume — sent to Max on /global/volume")
    speaker_offset: Field[float] = Field(0.0, min=0.0, max=360.0, step=1.0, description="Azimuth of speaker 0, added in Max's panner (°); 0 = placed by the layout")


class InOutGroup(BaseSettings):
    """Sender/receiver per domain: the light sender feeds the fixture and its receiver
    hears the fall sensor (plain UDP); the sound sender feeds Max and its receiver hears
    /WS/idle/blue/left and /right (real OSC)."""
    resolution:      Field[int] = Field(3600, access=Field.INIT, visible=False)
    osc_light_sender  : Group[OscLightSenderSettings]   = Group(OscLightSenderSettings, share=[resolution])
    udp_light_receiver: Group[UdpLightReceiverSettings] = Group(UdpLightReceiverSettings)
    osc_sound_sender  : Group[_OscSoundSettings]        = Group(_OscSoundSettings)
    osc_sound_receiver: Group[OscReceiverSettings]      = Group(OscReceiverSettings)


# ---------------------------------------------------------------------------
#  Pose feature groups  (same structure as hd_trio — keep all stages)
# ---------------------------------------------------------------------------

class BboxFeature(BaseSettings):
    frequency        : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency : Field[float] = Field(32.0)


class PointFeature(BaseSettings):
    confidence      : Group[nodes.DualConfidenceFilterSettings] = Group(nodes.DualConfidenceFilterSettings)
    sticky          : Group[nodes.StickyFillerSettings]      = Group(nodes.StickyFillerSettings)


    smoother         : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    prediction       : Group[nodes.PredictorSettings]         = Group(nodes.PredictorSettings)
    interpolator     : Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings)


class AngleFeature(BaseSettings):
    smoother    : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    prediction  : Group[nodes.PredictorSettings]         = Group(nodes.PredictorSettings)
    interpolator: Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings)
    rate_limiter: Group[nodes.RateLimiterSettings]       = Group(nodes.RateLimiterSettings)
    sticky      : Group[nodes.StickyFillerSettings]      = Group(nodes.StickyFillerSettings)


class AzimuthFeature(BaseSettings):
    smoother    : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    prediction  : Group[nodes.PredictorSettings]         = Group(nodes.PredictorSettings)
    interpolator: Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings)


class DistanceFeature(BaseSettings):
    smoother    : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    interpolator: Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings)


class VelocityFeature(BaseSettings):
    extractor   : Group[nodes.AngleVelocityExtractorSettings] = Group(nodes.AngleVelocityExtractorSettings)
    smoother    : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    prediction  : Group[nodes.PredictorSettings]         = Group(nodes.PredictorSettings)
    interpolator: Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings)
    sticky      : Group[nodes.StickyFillerSettings]      = Group(nodes.StickyFillerSettings)


class MotionFeature(BaseSettings):
    extractor     : Group[nodes.AngleMotionExtractorSettings] = Group(nodes.AngleMotionExtractorSettings)
    moving_average: Group[nodes.MovingAverageSmootherSettings] = Group(nodes.MovingAverageSmootherSettings)


class SimilarityFeature(BaseSettings):
    # In pipeline order, group steps on the SMOOTH poses: the posture similarity (distance in degrees →
    # 0..1) stamped on the poses, a present pair's gap held, the pair weighted by the arm deviation out of
    # neutral; then smoothed.
    posture              : Group[analytics.PostureSimilaritySettings] = Group(analytics.PostureSimilaritySettings)
    sticky               : Group[nodes.SimilarityStickyFillerSettings] = Group(nodes.SimilarityStickyFillerSettings)
    neutral_weight       : Group[NeutralWeightSettings]               = Group(NeutralWeightSettings)
    smoother             : Group[nodes.EuroSmootherSettings]          = Group(nodes.EuroSmootherSettings)
    # LERP: interpolated to the output rate (the motion gate has no settings), then the group sync: the group's
    # level by its mode and the gate on it, with hysteresis, written to the LERP group record for the consumers.
    interpolator         : Group[nodes.ChaseInterpolatorSettings]     = Group(nodes.ChaseInterpolatorSettings)
    group_sync           : Group[nodes.GroupSyncSettings]             = Group(nodes.GroupSyncSettings)


# ---------------------------------------------------------------------------
#  Pose pipeline group
# ---------------------------------------------------------------------------

class PcGroup(BaseSettings):
    """What only the PC runs by: its models' runtime and files, each model's run, in the order they run, and the
    perception's light."""
    runtime       : Field[Runtime] = Field(Runtime.TRT, access=Field.INIT, description="Runtime the models run on")
    onnx_path        : Field[str]       = Field("data/models", access=Field.INIT, visible=False)
    engine_path      : Field[str]       = Field("data/models", access=Field.INIT, visible=False)
    verbose          : Field[bool]      = Field(False, access=Field.INIT, description="Report each model's times")

    _model_share: list = [runtime.as_('runner.runtime'), onnx_path.as_('runner.onnx_path'), engine_path.as_('runner.engine_path'),
                          verbose.as_('runner.verbose')]

    pose_detector         : Group[PoseDetectorSettings]    = Group(PoseDetectorSettings, share=_model_share, description="The PC's pose model")
    perception_health     : Group[PerceptionHealthSettings] = Group(PerceptionHealthSettings, description="Whether perception keeps up with the cameras")


class PoseGroup(BaseSettings):
    pose_pipeline   : Group[pipeline.PosePipelineSettings]   = Group(pipeline.PosePipelineSettings)
    angle_calibrator: Group[nodes.AngleCalibratorSettings]   = Group(nodes.AngleCalibratorSettings)
    leg_deviation_extractor: Group[nodes.LegDeviationExtractorSettings] = Group(nodes.LegDeviationExtractorSettings)
    arm_deviation_extractor: Group[nodes.ArmDeviationExtractorSettings] = Group(nodes.ArmDeviationExtractorSettings)
    arm_travel_extractor: Group[nodes.ArmTravelExtractorSettings] = Group(nodes.ArmTravelExtractorSettings)
    torso_tilt_extractor: Group[nodes.TorsoTiltExtractorSettings] = Group(nodes.TorsoTiltExtractorSettings)
    bbox            : Group[BboxFeature]                     = Group(BboxFeature)
    point           : Group[PointFeature]                    = Group(PointFeature)
    angle           : Group[AngleFeature]                    = Group(AngleFeature)
    azimuth         : Group[AzimuthFeature]                  = Group(AzimuthFeature)
    distance        : Group[DistanceFeature]                 = Group(DistanceFeature)
    velocity       : Group[VelocityFeature]                 = Group(VelocityFeature)
    motion          : Group[MotionFeature]                   = Group(MotionFeature)
    similarity      : Group[SimilarityFeature]               = Group(SimilarityFeature)
    # LERP: the hit sync records the hit poses and writes the streak of alike ones to the group record (pose/hit_sync.py).
    hit_sync        : Group[HitSyncSettings]                 = Group(HitSyncSettings)
    window_raw      : Group[window.WindowNodeSettings]       = Group(window.WindowNodeSettings)
    window_clean    : Group[window.WindowNodeSettings]       = Group(window.WindowNodeSettings)
    window_smooth   : Group[window.WindowNodeSettings]       = Group(window.WindowNodeSettings)
    window_predict  : Group[window.WindowNodeSettings]       = Group(window.WindowNodeSettings)
    window_lerp     : Group[window.WindowNodeSettings]       = Group(window.WindowNodeSettings)


# ---------------------------------------------------------------------------
#  Session group (recording lifecycle — independent of the state machine)
# ---------------------------------------------------------------------------

class _ChunkedRecorderSettings(RecorderSettings):
    """The session's video recorder, its long recordings cut into chunks."""
    chunks: Group[ChunkSettings] = Group(ChunkSettings, defaults={"split_seconds": 10}, description="The recording's chunks")


class SessionGroup(BaseSettings):
    """App session group: its start and stop go to the video recorder, which splits its chunks.
    Recording is decoupled from the state machine: it works stand-alone and during session mode,
    and nothing here touches the state machine."""
    start:         Field[bool]  = Field(False, widget=Widget.button, description="Start recording")
    stop:          Field[bool]  = Field(False, widget=Widget.button, description="Stop recording")
    output_path:   Field[str]   = Field("recordings", access=Field.INIT, description="Recordings output directory")
    name:          Field[str]   = Field("", widget=Widget.input, description="Recording group ID")

    _recorder_share: list = [start, stop, name, output_path]

    osc:      Group[OscReceiverSettings]    = Group(OscReceiverSettings)
    video:    Group[_ChunkedRecorderSettings] = Group(_ChunkedRecorderSettings, share=_recorder_share)
    # The tracker diagnosis journal runs for the whole app run while enabled, so it deliberately
    # does not share the session start/stop buttons.
    journal:  Group[TrackerJournalSettings] = Group(TrackerJournalSettings)


# ---------------------------------------------------------------------------
#  Render settings
# ---------------------------------------------------------------------------

class _TrackerCompositorSettings(render.TrackerCompositorSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="Pipeline stage for pose data")
    box_stage: Field[Stage] = Field(Stage.RAW, description="Pipeline stage of the bounding boxes")

class _PoseCompositorSettings(render.PoseCompositorSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="Pipeline stage for camera crop")
    back_stage: Field[Stage] = Field(Stage.CLEAN, description="Pipeline stage of the back line (black, 3x wide)")
    middle_stage: Field[Stage] = Field(Stage.SMOOTH, description="Pipeline stage of the middle line (white, 2x wide)")
    front_stage: Field[Stage] = Field(Stage.PREDICT, description="Pipeline stage of the front line (track color)")

class _MotionTimeDrawSettings(render.MotionTimeDrawSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="Pipeline stage for pose data")

class _DataLayerSettings(render.DataLayerSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="Pipeline stage for pose data")


class PreviewGroup(BaseSettings):
    tracker: Group[_TrackerCompositorSettings] = Group(_TrackerCompositorSettings)
    pose   : Group[_PoseCompositorSettings]    = Group(_PoseCompositorSettings)


class PlayheadFeatureSelect(IntEnum):
    """The playhead data layers' feature (keys PLAYHEAD_FEATURE_MAP); one member, so the
    field is hidden from the panel."""
    PlayheadOffset    = 0


class PlayheadDataLayerSettings(BaseSettings):
    """App-owned data-layer settings (mirrors DataLayerSettings, but its own feature enum).

    Drives the generic FeatureWindowLayer/FeatureFrameLayer over the app's playhead offset.
    Defaults off (mode NONE) and to the LERP stage — the only stage where the features exist.
    Set the generic ``data.mode`` to NONE when enabling this to avoid two graphs overlapping.
    """
    stage:             Field[Stage]               = Field(Stage.LERP)
    mode:              Field[render.LayerMode]            = Field(render.LayerMode.NONE)
    feature_field:     Field[PlayheadFeatureSelect] = Field(PlayheadFeatureSelect.PlayheadOffset, visible=False)
    line_width:        Field[float]               = Field(3.0)
    line_smooth:       Field[float]               = Field(1.0)
    use_scores:        Field[bool]                = Field(False)
    render_labels:     Field[bool]                = Field(True)
    left:              Field[Color]               = Field(Color(1.0, 0.5, 0.0), description="The pose's left side")
    right:             Field[Color]               = Field(Color(0.0, 1.0, 1.0), description="The pose's right side")
    use_history_color: Field[bool]                = Field(False)
    history:           Field[Color]               = Field(Color(0.5, 0.5, 0.5), description="The lines' one color, as a history")
    angle_offset:     Field[render.AngleOffset]         = Field(render.AngleOffset.NONE, description="Shift ±π angles before drawing: HALF_PI puts the seam at -π/2, PI at 0")


class ColorSettings(BaseSettings):
    """The players' colors, one per track id (one color picker per player in the panel)."""
    player_0: Field[Color] = Field(Color(1.0, 0.0, 0.0), description="Player 0's color")
    player_1: Field[Color] = Field(Color(0.0, 0.0, 1.0), description="Player 1's color")
    player_2: Field[Color] = Field(Color(0.0, 1.0, 0.0), description="Player 2's color")
    player_3: Field[Color] = Field(Color(1.0, 1.0, 0.0), description="Player 3's color")
    player_4: Field[Color] = Field(Color(1.0, 0.0, 1.0), description="Player 4's color")
    player_5: Field[Color] = Field(Color(0.0, 1.0, 1.0), description="Player 5's color")
    player_6: Field[Color] = Field(Color(1.0, 0.5, 0.0), description="Player 6's color")
    player_7: Field[Color] = Field(Color(0.5, 0.0, 1.0), description="Player 7's color")

    @property
    def track_colors(self) -> list[Color]:
        """The players' colors, in track id order."""
        return [self.player_0, self.player_1, self.player_2, self.player_3,
                self.player_4, self.player_5, self.player_6, self.player_7]

    @property
    def track_color_tuples(self) -> list[tuple[float, float, float, float]]:
        """The players' colors as RGBA tuples."""
        return [c.to_tuple() for c in self.track_colors]


class BeamLightSimSettings(BaseSettings):
    """The render's simulation of the bar in beam mode: the four beam lights as lines on the
    walls."""
    width: Field[float] = Field(15.0, min=0.0, max=90.0, step=0.5, description="Solid width of a beam light's line on the wall (deg)")
    blur: Field[float] = Field(6.0,  min=0.0, max=45.0, step=0.5, description="Soft falloff on each side of the line (deg); 0 = a hard edge")
    flash_seconds: Field[float] = Field(1.0, min=0.0, max=5.0, step=0.05, description="Flash marker: seconds a flash stays drawn, fading out; 0 = off")


class WhiteSpaceWindowManagerSettings(WindowManagerSettings):
    """The render's window"""
    window_0: Group[WindowSettings]        = Group(WindowSettings)


class RenderSettings(BaseSettings):
    layout:      Field[Layout]     = Field(Layout.CAMERA, widget=Widget.select,
                                           description="CAMERA: the cameras' rows; POSE: the three longest-present poses, large")
    camera_view: Field[CameraView] = Field(CameraView.BOTH, widget=Widget.select,
                                           description="Which camera row to show: the delivered frames, the 360° strip, or both")
    azimuth_overlay: Field[bool] = Field(True, description="Eye (solid) and bbox (faint) azimuth lines over the projection row")
    pose_figures:    Field[bool] = Field(True, description="Each pose as a figure over the projection row, at its azimuth")
    view_tilt:   Field[float] = Field(0.0, access=Field.INIT, visible=False, description="Where the straight images look (°), shared from the root — relayed to the panorama layer")
    preview:     Group[PreviewGroup]        = Group(PreviewGroup)
    data_time:   Group[_MotionTimeDrawSettings] = Group(_MotionTimeDrawSettings)
    data:        Group[_DataLayerSettings]  = Group(_DataLayerSettings)
    playhead_data: Group[PlayheadDataLayerSettings] = Group(PlayheadDataLayerSettings)
    beam_light_sim: Group[BeamLightSimSettings] = Group(BeamLightSimSettings)
    # Shared down from the root so the panorama can size itself to the picture the mount
    # actually delivers; it moves nothing, the warp has already levelled the frame.
    panorama:    Group[render.PanoramaCompositorSettings] = Group(render.PanoramaCompositorSettings, share=[view_tilt])
    colors:      Group[ColorSettings]       = Group(ColorSettings)
    window:      Group[WhiteSpaceWindowManagerSettings] = Group(WhiteSpaceWindowManagerSettings, pinned=False)      # the output is the light's frames


# ---------------------------------------------------------------------------
#  Root settings
# ---------------------------------------------------------------------------


class SetupSettings(BaseSettings):
    """The machine and the site: the cameras, the tracker, the pose, the light, the render and the links."""
    max_players     : Field[int]   = Field(4, access=Field.INIT, description="Players tracked at most: the id slots 0..N−1")
    num_cams     : Field[int]   = Field(4, access=Field.INIT)
    input_fps       : Field[float] = Field(30.0, min=1.0, max=120.0, access=Field.INIT)
    light_rate      : Field[float] = Field(32.0, min=1.0, max=120.0, description="Light tick rate: fixture frame rate, conductor clock, LERP step (fps)")
    light_resolution: Field[int]   = Field(300, min=10, max=1000, access=Field.INIT, description="Projection resolution (pixels per turn)")
    fov             : Field[float] = Field(127.0, access=Field.INIT, description="Azimuth span of each delivered camera frame (°), baked in at open")
    resolution      : Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Sensor mode for all cameras")
    view_tilt       : Field[float] = Field(0.0, access=Field.INIT, description="Where the straight images look (°), positive = up, the same for all four")
    frame_height    : Field[int]   = Field(0, min=0, step=16, access=Field.INIT, description="Rows of the cameras' frames (px); 0 = the sensor mode's rows")
    spin_down_seconds: Field[float] = Field(10.0, min=1.0, max=60.0, step=0.5, visible=False, description="S9–S11 wall fade (s), tying the states slider to the wind_down layer")

    # In panel order: what you look at, what you capture, the wires out, the sensors, what is made of
    # them, and what the consumer does with it.
    render : Group[RenderSettings]  = Group(RenderSettings, share=[view_tilt])
    session: Group[SessionGroup]    = Group(SessionGroup, share=[input_fps.as_('video.fps')])
    inout  : Group[InOutGroup]      = Group(InOutGroup, share=[light_resolution.as_('resolution')])
    camera : Group[OakGroup]        = Group(OakGroup, share=[input_fps.as_('cam_0.requested_fps'), input_fps.as_('cam_1.requested_fps'), input_fps.as_('cam_2.requested_fps'), input_fps.as_('cam_3.requested_fps'),
                                                             input_fps.as_('simulator.fps'), input_fps.as_('frame_sync.fps'),
                                                             input_fps.as_('tracklet_sync.fps'), frame_height, resolution])
    # Its own group, not under `camera`: the tracker fuses the cameras' output, as `pose` does, and
    # nothing in it is a camera setting. The frame's shape is shared in straight from the root.
    tracker: Group[PanoramicTrackerSettings] = Group(PanoramicTrackerSettings, share=[fov, resolution, view_tilt, frame_height])
    box_predictor: Group[BoxPredictorSettings] = Group(BoxPredictorSettings, description="The players' boxes: their age and prediction")
    pc     : Group[PcGroup]         = Group(PcGroup, description="What only the PC runs by")
    # The LERP stage is ticked by the light conductor, so its interpolators step at the light rate.
    pose   : Group[PoseGroup]       = Group(PoseGroup, share=[input_fps.as_('bbox.frequency'), light_rate.as_('bbox.output_frequency'),
                                                              input_fps.as_('point.interpolator.input_frequency'), input_fps.as_('angle.interpolator.input_frequency'), input_fps.as_('azimuth.interpolator.input_frequency'), input_fps.as_('distance.interpolator.input_frequency'), input_fps.as_('velocity.interpolator.input_frequency'), input_fps.as_('similarity.interpolator.input_frequency'),
                                                              light_rate.as_('point.interpolator.output_frequency'), light_rate.as_('angle.interpolator.output_frequency'), light_rate.as_('azimuth.interpolator.output_frequency'), light_rate.as_('distance.interpolator.output_frequency'), light_rate.as_('velocity.interpolator.output_frequency'), light_rate.as_('similarity.interpolator.output_frequency')])
    light  : Group[LightSettings]   = Group(LightSettings, share=[light_rate, light_rate.as_('clock.light_rate'), light_rate.as_('motor.light_rate'),
                                                                  light_resolution.as_('light_resolution'), fov,
                                                                  spin_down_seconds.as_('beam_layers.beam_wind_down.spin_down_seconds'),
                                                                  spin_down_seconds.as_('beam_layers.beam_sync_wind_down.spin_down_seconds')])
    # The pose instrument's values: its own root group, not a layer group (POSE_INSTRUMENT.md, Settings).
    pose_instrument: Group[PoseInstrumentSettings] = Group(PoseInstrumentSettings)
    states : Group[StateMachineSettings] = Group(StateMachineSettings, share=[spin_down_seconds])
    panel : Group[PanelSettings]    = Group(PanelSettings)


class Settings(BaseSettings):
    setup: Group[SetupSettings] = Group(SetupSettings)
