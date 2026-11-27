"""White Space settings — 3-camera panoramic installation with circular LED output.

Its root ``Settings`` holds ``setup``, whose files are in ``apps/white_space/data/settings/setup/``.
"""

from enum import IntEnum, auto

from modules.settings import BaseSettings, Field, Group, Widget
from modules.panel import PanelSettings
from modules.camera import CameraHealthSettings, CameraResolution, ModelChain
from modules.camera.oakd import OakCameraSettings, WarpSettings
from modules.recording import ChunkTimerSettings, PlayerSettings, RecorderSettings, Track
from modules import render
from modules.inout import OscSoundSettings, OscReceiverSettings
from modules.tracker import PanoramicTrackerSettings
from modules.pose import nodes, trackers, window, analytics
from modules.inference import CameraSyncSettings, CropExtractorSettings, InferenceSettings, ModelType, PersonDetectorSettings, \
    PoseEstimatorSettings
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

class WhiteSpaceCameraSettings(OakCameraSettings):
    """One of white_space's mono OAK-Ds: an OAK-D's settings and its device warp's calibration."""
    warp: Group[WarpSettings] = Group(WarpSettings)


class OakGroup(BaseSettings):
    fov               : Field[float]           = Field(127.0, access=Field.INIT, description="Camera horizontal FOV (°), quoted for the full sensor width")
    num_cams       : Field[int]             = Field(4, access=Field.INIT, visible=False, description="Number of cameras")
    fps               : Field[float]           = Field(30.0, min=1.0, max=120.0, access=Field.INIT, description="Camera frame rate")
    model_chain       : Field[ModelChain]      = Field(ModelChain.DETECTOR, access=Field.INIT, description="Models on the cameras: OFF, or DETECTOR (YOLO and its tracker, on the devices)")
    color             : Field[bool]            = Field(False, access=Field.INIT, description="Color camera (False = mono)")
    square            : Field[bool]            = Field(True, access=Field.INIT, description="Use square aspect ratio")
    resolution        : Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Sensor mode, all four cameras. P800 is the full readout, P720 a vertical crop")
    sim_enabled       : Field[bool]            = Field(False, access=Field.INIT, description="Enable simulation mode")
    replay            : Field[bool]            = Field(False, access=Field.INIT, description="Play on the host without an OAK device: detector and tracker in software")
    model_path        : Field[str]             = Field("data/models", access=Field.INIT, description="Model files directory")
    flood_light    : Field[float]           = Field(0.8, min=0.0, max=1.0, widget=Widget.slider, description="IR flood light")
    view_tilt         : Field[float]           = Field(0.0, access=Field.INIT, description="Where all four straight images look (°), positive = up; sizes the frame")
    lens_fov          : Field[float]           = Field(0.0, access=Field.INIT, step=0.1, description="Field (°) the lens spans across the full sensor width; 0 = same as fov")
    lens_center_x     : Field[float]           = Field(0.0, access=Field.INIT, step=0.5, description="Optical center offset from the frame center (px), full sensor mode")
    lens_center_y     : Field[float]           = Field(0.0, access=Field.INIT, step=0.5, description="Optical center offset from the frame center (px), positive = down")
    auto_exposure     : Field[bool]            = Field(True, widget=Widget.switch, description="Auto exposure, all four cameras")

    straighten        : Field[bool]            = Field(False, widget=Widget.button, description="Straighten every camera: each warp rebuilt from its IMU reading (reopens them)")

    _cam_share: list = [fps, color, square, model_chain, resolution, model_path, flood_light, fov, view_tilt,
                        lens_fov, lens_center_x, lens_center_y, auto_exposure]

    cam_0     : Group[WhiteSpaceCameraSettings]     = Group(WhiteSpaceCameraSettings, share=_cam_share)
    cam_1     : Group[WhiteSpaceCameraSettings]     = Group(WhiteSpaceCameraSettings, share=_cam_share)
    cam_2     : Group[WhiteSpaceCameraSettings]     = Group(WhiteSpaceCameraSettings, share=_cam_share)
    cam_3     : Group[WhiteSpaceCameraSettings]     = Group(WhiteSpaceCameraSettings, share=_cam_share)
    camera_health: Group[CameraHealthSettings]   = Group(CameraHealthSettings)
    simulator : Group[PlayerSettings]         = Group(PlayerSettings, share=[num_cams, fps], defaults={"expected_tracks": [Track.VIDEO, Track.TRACKLETS]})
    person_detector  : Group[PersonDetectorSettings] = Group(PersonDetectorSettings)     # the PC detector, live and in playback
    frame_sync: Group[CameraSyncSettings]         = Group(CameraSyncSettings, share=[fps])
    tracklet_sync: Group[CameraSyncSettings]      = Group(CameraSyncSettings, share=[fps])

    @property
    def cameras(self) -> list[WhiteSpaceCameraSettings]:
        return [self.cam_0, self.cam_1, self.cam_2, self.cam_3]


# ---------------------------------------------------------------------------
#  InOut group (OSC only — no ArtNet, light output via WSPipeline UDP)
# ---------------------------------------------------------------------------

class _OscSoundSettings(OscSoundSettings):
    stage: Field[Stage] = Field(Stage.LERP, description="Pipeline stage to read poses from")
    volume: Field[float] = Field(1.0, min=0.0, max=1.0, step=0.01, newline=True, pinned=True, description="Main sound volume — sent to Max on /global/volume")
    speaker_offset: Field[float] = Field(0.0, min=0.0, max=360.0, step=1.0, description="Azimuth of speaker 0, added in Max's panner (°); 0 = placed by the layout")


class InOutGroup(BaseSettings):
    """Sender/receiver per domain: the light sender feeds the fixture and its receiver
    hears the fall sensor (plain UDP); the sound sender feeds Max and its receiver hears
    /WS/idle/blue/left and /right (real OSC)."""
    max_players:     Field[int] = Field(8,   access=Field.INIT, visible=False)
    resolution:      Field[int] = Field(3600, access=Field.INIT, visible=False)
    osc_light_sender  : Group[OscLightSenderSettings]   = Group(OscLightSenderSettings, share=[resolution])
    udp_light_receiver: Group[UdpLightReceiverSettings] = Group(UdpLightReceiverSettings)
    osc_sound_sender  : Group[_OscSoundSettings]        = Group(_OscSoundSettings, share=[max_players])
    osc_sound_receiver: Group[OscReceiverSettings]      = Group(OscReceiverSettings)


# ---------------------------------------------------------------------------
#  Pose feature groups  (same structure as hd_trio — keep all stages)
# ---------------------------------------------------------------------------

class BboxFeature(BaseSettings):
    frequency        : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency : Field[float] = Field(32.0)


class PointFeature(BaseSettings):
    frequency       : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency: Field[float] = Field(32.0)

    confidence      : Group[nodes.DualConfidenceFilterSettings] = Group(nodes.DualConfidenceFilterSettings)
    sticky          : Group[nodes.StickyFillerSettings]      = Group(nodes.StickyFillerSettings)


    smoother         : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    prediction       : Group[nodes.PredictorSettings]         = Group(nodes.PredictorSettings)
    interpolator     : Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])


class AngleFeature(BaseSettings):
    frequency       : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency: Field[float] = Field(32.0)

    smoother    : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    prediction  : Group[nodes.PredictorSettings]         = Group(nodes.PredictorSettings)
    interpolator: Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])
    rate_limiter: Group[nodes.RateLimiterSettings]       = Group(nodes.RateLimiterSettings)
    sticky      : Group[nodes.StickyFillerSettings]      = Group(nodes.StickyFillerSettings)


class AzimuthFeature(BaseSettings):
    frequency       : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency: Field[float] = Field(32.0)

    smoother    : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    prediction  : Group[nodes.PredictorSettings]         = Group(nodes.PredictorSettings)
    interpolator: Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])


class DistanceFeature(BaseSettings):
    frequency       : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency: Field[float] = Field(32.0)

    smoother    : Group[nodes.EuroSmootherSettings]      = Group(nodes.EuroSmootherSettings)
    interpolator: Group[nodes.ChaseInterpolatorSettings] = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])


class VelocityFeature(BaseSettings):
    frequency       : Field[float] = Field(30.0, access=Field.INIT)
    output_frequency: Field[float] = Field(32.0)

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
    output_frequency: Field[float] = Field(32.0)
    max_players     : Field[int]   = Field(3, min=1, max=16, access=Field.INIT, description="Players tracked at most, the similarity row's width (shared from root)")

    # In pipeline order, group steps on the SMOOTH poses: the posture similarity (distance in degrees →
    # 0..1) stamped on the poses, a present pair's gap held, the pair weighted by the arm deviation out of
    # neutral; then smoothed.
    posture              : Group[analytics.PostureSimilaritySettings] = Group(analytics.PostureSimilaritySettings, share=[max_players])
    sticky               : Group[nodes.SimilarityStickyFillerSettings] = Group(nodes.SimilarityStickyFillerSettings)
    neutral_weight       : Group[NeutralWeightSettings]               = Group(NeutralWeightSettings)
    smoother             : Group[nodes.EuroSmootherSettings]          = Group(nodes.EuroSmootherSettings)
    # LERP: interpolated to the output rate (the motion gate has no settings), then the group sync: the group's
    # level by its mode and the gate on it, with hysteresis, written to the LERP group record for the show.
    interpolator         : Group[nodes.ChaseInterpolatorSettings]     = Group(nodes.ChaseInterpolatorSettings, share=[frequency.as_('input_frequency'), output_frequency])
    group_sync           : Group[nodes.GroupSyncSettings]             = Group(nodes.GroupSyncSettings)


# ---------------------------------------------------------------------------
#  Pose pipeline group
# ---------------------------------------------------------------------------

class PoseGroup(BaseSettings):
    max_players      : Field[int]       = Field(3, min=1, max=16, access=Field.INIT, description="Players tracked at most (shared from root max_players)")
    model_type       : Field[ModelType] = Field(ModelType.TRT, access=Field.INIT)
    onnx_path        : Field[str]       = Field("data/models", access=Field.INIT, visible=False)
    engine_path      : Field[str]       = Field("data/models", access=Field.INIT, visible=False)
    verbose          : Field[bool]      = Field(False, access=Field.INIT)
    frequency        : Field[float]     = Field(30.0, access=Field.INIT)
    output_frequency : Field[float]     = Field(32.0, min=1.0, max=120.0, description="LERP tick rate (fps, shared from the root light_rate)")

    _feature_share: list = [frequency, output_frequency]

    pose            : Group[PoseEstimatorSettings]           = Group(PoseEstimatorSettings, share=[max_players, model_type, onnx_path, engine_path, verbose])
    inference       : Group[InferenceSettings]               = Group(InferenceSettings)
    pose_crop       : Group[CropExtractorSettings]           = Group(CropExtractorSettings, share=[max_players])
    angle_extractor : Group[nodes.AngleExtractorSettings]    = Group(nodes.AngleExtractorSettings)
    angle_calibrator: Group[nodes.AngleCalibratorSettings]   = Group(nodes.AngleCalibratorSettings)
    leg_deviation_extractor: Group[nodes.LegDeviationExtractorSettings] = Group(nodes.LegDeviationExtractorSettings)
    arm_deviation_extractor: Group[nodes.ArmDeviationExtractorSettings] = Group(nodes.ArmDeviationExtractorSettings)
    arm_travel_extractor: Group[nodes.ArmTravelExtractorSettings] = Group(nodes.ArmTravelExtractorSettings)
    torso_tilt_extractor: Group[nodes.TorsoTiltExtractorSettings] = Group(nodes.TorsoTiltExtractorSettings)
    bbox            : Group[BboxFeature]                     = Group(BboxFeature, share=_feature_share)
    point           : Group[PointFeature]                    = Group(PointFeature, share=_feature_share)
    angle           : Group[AngleFeature]                    = Group(AngleFeature, share=_feature_share)
    azimuth         : Group[AzimuthFeature]                  = Group(AzimuthFeature, share=_feature_share)
    distance        : Group[DistanceFeature]                 = Group(DistanceFeature, share=_feature_share)
    velocity       : Group[VelocityFeature]                 = Group(VelocityFeature, share=_feature_share)
    motion          : Group[MotionFeature]                   = Group(MotionFeature)
    similarity      : Group[SimilarityFeature]               = Group(SimilarityFeature, share=[frequency, output_frequency, max_players])
    # LERP: the hit sync records the hit poses and writes the streak of alike ones to the group record (pose/hit_sync.py).
    hit_sync        : Group[HitSyncSettings]                 = Group(HitSyncSettings)
    window_raw      : Group[window.WindowNodeSettings]       = Group(window.WindowNodeSettings)
    window_clean    : Group[window.WindowNodeSettings]       = Group(window.WindowNodeSettings)
    window_smooth   : Group[window.WindowNodeSettings]       = Group(window.WindowNodeSettings)
    window_predict  : Group[window.WindowNodeSettings]       = Group(window.WindowNodeSettings)
    window_lerp     : Group[window.WindowNodeSettings]       = Group(window.WindowNodeSettings)


# ---------------------------------------------------------------------------
#  Session group (recording lifecycle — independent of the show state machine)
# ---------------------------------------------------------------------------

class SessionGroup(BaseSettings):
    """App session group — composes ChunkTimerSettings with app-specific recorders.
    Recording is decoupled from the show: it works stand-alone and during session mode,
    and nothing here touches the state machine."""
    num_cams:   Field[int]   = Field(4, access=Field.INIT, description="Number of cameras")
    fps:           Field[float] = Field(30.0, access=Field.INIT, description="Camera frame rate")

    start:         Field[bool]  = Field(False, widget=Widget.button, description="Start recording")
    stop:          Field[bool]  = Field(False, widget=Widget.button, description="Stop recording")
    output_path:   Field[str]   = Field("recordings", access=Field.INIT, description="Recordings output directory")
    name:          Field[str]   = Field("", widget=Widget.input, description="Recording group ID")
    split:         Field[bool]  = Field(False, widget=Widget.button, description="Split chunk", visible=False)
    split_seconds: Field[float] = Field(10, min=1, max=60, widget=Widget.number, description="Split recording into chunks (seconds)")

    _session_share:  list = [start, stop, split, split_seconds]
    _recorder_share: list = [start, stop, split, name, output_path]

    osc:      Group[OscReceiverSettings]    = Group(OscReceiverSettings)
    control:  Group[ChunkTimerSettings]     = Group(ChunkTimerSettings, share=_session_share)
    video:    Group[RecorderSettings]       = Group(RecorderSettings, share=_recorder_share + [num_cams, fps])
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
    use_history_color: Field[bool]                = Field(False)
    angle_offset:      Field[render.AngleOffset]         = Field(render.AngleOffset.NONE, description="Shift ±π angles before drawing: HALF_PI puts the seam at -π/2, PI at 0")


class BeamLightSimSettings(BaseSettings):
    """The render's simulation of the bar in beam mode: the four beam lights as lines on the
    walls."""
    width: Field[float] = Field(15.0, min=0.0, max=90.0, step=0.5, description="Solid width of a beam light's line on the wall (deg)")
    blur: Field[float] = Field(6.0,  min=0.0, max=45.0, step=0.5, description="Soft falloff on each side of the line (deg); 0 = a hard edge")
    flash_seconds: Field[float] = Field(1.0, min=0.0, max=5.0, step=0.05, description="Flash marker: seconds a flash stays drawn, fading out; 0 = off")


class RenderSettings(BaseSettings):
    layout:      Field[Layout]     = Field(Layout.CAMERA, widget=Widget.select,
                                           description="CAMERA: the cameras' rows; POSE: the three longest-present poses, large")
    camera_view: Field[CameraView] = Field(CameraView.BOTH, widget=Widget.select,
                                           description="Which camera row to show: the delivered frames, the 360° strip, or both")
    azimuth_overlay: Field[bool] = Field(True, description="Eye (solid) and bbox (faint) azimuth lines over the projection row")
    pose_figures:    Field[bool] = Field(True, description="Each pose as a figure over the projection row, at its azimuth")
    num_cams:    Field[int]  = Field(4, access=Field.INIT, visible=False, description="Number of cameras")
    max_players: Field[int]  = Field(4, access=Field.INIT, visible=False, description="Players tracked at most (shared from the root): the pose row's columns")
    view_tilt:   Field[float] = Field(0.0, access=Field.INIT, visible=False, description="Where the straight images look (°), shared from the root — relayed to the panorama layer")
    preview:     Group[PreviewGroup]        = Group(PreviewGroup)
    data_time:   Group[_MotionTimeDrawSettings] = Group(_MotionTimeDrawSettings)
    data:        Group[_DataLayerSettings]  = Group(_DataLayerSettings)
    playhead_data: Group[PlayheadDataLayerSettings] = Group(PlayheadDataLayerSettings)
    beam_light_sim: Group[BeamLightSimSettings] = Group(BeamLightSimSettings)
    # Shared down from the root so the panorama can size itself to the picture the mount
    # actually delivers; it moves nothing, the warp has already levelled the frame.
    panorama:    Group[render.PanoramaCompositorSettings] = Group(render.PanoramaCompositorSettings, share=[view_tilt])
    colors:      Group[render.ColorSettings] = Group(render.ColorSettings)


class CadenceSettings(BaseSettings):
    """Pinned: the drops counted where they happen, on the way from the cameras to the poses."""
    frame_sync_drops:    Field[int] = Field(0, access=Field.READ, pinned=True, label="Frame sync drops",
                                            description="Camera frames the frames' sync dropped, its queue full")
    tracklet_sync_drops: Field[int] = Field(0, access=Field.READ, pinned=True, label="Tracklet sync drops",
                                            description="Tracklet messages the tracklets' sync dropped, its queue full")
    upload_drops:        Field[int] = Field(0, access=Field.READ, pinned=True, label="Upload drops",
                                            description="Camera sets the uploader dropped whole, its queue full")
    pose_drops:          Field[int] = Field(0, access=Field.READ, pinned=True, label="Pose drops",
                                            description="Image sets, pose batches and pose pipeline pushes dropped, handed on as missing")


# ---------------------------------------------------------------------------
#  Root settings
# ---------------------------------------------------------------------------

class WindowsSettings(WindowManagerSettings):
    """The render's window"""
    window_0: Group[WindowSettings]        = Group(WindowSettings)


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
    # The lens, shared by all four — read off their calibrations; see CALIBRATION.md, Camera.
    lens_fov        : Field[float] = Field(0.0, access=Field.INIT, step=0.1, description="Field (°) the lens spans across the full sensor width; 0 = same as fov")
    lens_center_x   : Field[float] = Field(0.0, access=Field.INIT, step=0.5, description="Optical center offset from the frame center (px), full sensor mode")
    lens_center_y   : Field[float] = Field(0.0, access=Field.INIT, step=0.5, description="Optical center offset from the frame center (px), positive = down")
    spin_down_seconds: Field[float] = Field(10.0, min=1.0, max=60.0, step=0.5, visible=False, description="S9–S11 wall fade (s), tying the states slider to the wind_down layer")

    # In panel order: what you look at, what you capture, the wires out, the sensors, what is made of
    # them, and what the show does with it.
    render : Group[RenderSettings]  = Group(RenderSettings, share=[max_players, num_cams, view_tilt])
    windows: Group[WindowsSettings] = Group(WindowsSettings)
    session: Group[SessionGroup]    = Group(SessionGroup, share=[num_cams, input_fps.as_('fps')])
    inout  : Group[InOutGroup]      = Group(InOutGroup, share=[max_players, light_resolution.as_('resolution')])
    camera : Group[OakGroup]        = Group(OakGroup, share=[num_cams, input_fps.as_('fps'), fov, view_tilt, resolution,
                                                             lens_fov, lens_center_x, lens_center_y])
    # Its own group, not under `camera`: the tracker fuses the cameras' output, as `pose` does, and
    # nothing in it is a camera setting. The frame's shape is shared in straight from the root.
    tracker: Group[PanoramicTrackerSettings] = Group(PanoramicTrackerSettings, share=[fov, resolution, view_tilt,
                                                                                      lens_fov, lens_center_x, lens_center_y])
    # The LERP stage is ticked by the light conductor, so its interpolators step at the light rate.
    pose   : Group[PoseGroup]       = Group(PoseGroup, share=[max_players, input_fps.as_('frequency'), light_rate.as_('output_frequency')])
    light  : Group[LightSettings]   = Group(LightSettings, share=[max_players, num_cams, light_rate, light_resolution.as_('light_resolution'), fov, spin_down_seconds])
    # The pose instrument's values: its own root group, not a layer group (POSE_INSTRUMENT.md, Settings).
    pose_instrument: Group[PoseInstrumentSettings] = Group(PoseInstrumentSettings)
    states : Group[StateMachineSettings] = Group(StateMachineSettings, share=[spin_down_seconds])
    cadence: Group[CadenceSettings] = Group(CadenceSettings)
    panel : Group[PanelSettings]    = Group(PanelSettings)


class Settings(BaseSettings):
    setup: Group[SetupSettings] = Group(SetupSettings)
