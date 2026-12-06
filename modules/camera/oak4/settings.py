"""One OAK4 camera's settings: a rig camera's; the device (`Oak4DeviceSettings`), the sensor (`Oak4SensorSettings`,
its exposure and its color), the reprojection (`Oak4ReprojectionSettings`), the depth (`DepthSettings`) and the IR
lights (`oak_device.IrLightSettings`), groups an app's camera class adds, the last two when it uses depth. Pure data;
`Oak4DeviceReadout`, `Oak4ExposureControl`, `ColorControl`, `IrLightControl` and `DepthControl` write them."""

from .. import CameraResolution, RigCameraSettings, Rotation, StreamSettings
from ..oak_device import AntiBanding, COMPENSATION_RANGE, ColorSettings
from modules.settings import BaseSettings, Field, Group, Widget
from modules.utils import Rect, Verdict

from .device import CameraLink
from .sensor import EXPOSURE_RANGE, ISO_RANGE, DEPTH_SCORE_RANGE, FAR_LIMIT_M


class Oak4ExposureSettings(BaseSettings):
    """The OAK4's IMX586's exposure, in the order it is sent: what auto exposure works within, auto exposure, the
    manual values, each beside the one in use, and the part of the frame auto exposure measures. `exposure` and `iso`
    are the user's manual values, the `_used` fields what the sensor uses now."""
    auto_iso_limit: Field[int]  = Field(ISO_RANGE[1], min=ISO_RANGE[0], max=ISO_RANGE[1], widget=Widget.slider, description="Highest ISO auto exposure may use")
    anti_banding:   Field[AntiBanding] = Field(AntiBanding.MAINS_50_HZ, description="Mains flicker auto exposure avoids")
    exposure_compensation: Field[int] = Field(0, min=COMPENSATION_RANGE[0], max=COMPENSATION_RANGE[1], widget=Widget.slider, description="Auto exposure target, darker or brighter")
    auto_exposure:  Field[bool] = Field(True, block=True, description="Auto exposure")
    auto_exposure_lock: Field[bool] = Field(False, description="Hold auto exposure where it is now")
    exposure:       Field[int]  = Field(EXPOSURE_RANGE[0], min=EXPOSURE_RANGE[0], max=EXPOSURE_RANGE[1], widget=Widget.slider, description="Exposure (µs)")
    exposure_used:  Field[int]  = Field(0, access=Field.DISPLAY, saved=False, description="Exposure the sensor uses now (µs)")
    iso:            Field[int]  = Field(ISO_RANGE[0], min=ISO_RANGE[0], max=ISO_RANGE[1], widget=Widget.slider, description="ISO")
    iso_used:       Field[int]  = Field(0, access=Field.DISPLAY, saved=False, description="ISO the sensor uses now")
    exposure_region: Field[Rect] = Field(Rect(0.0, 0.0, 1.0, 1.0), min=0.0, max=1.0, block=True, description="Part of the delivered frame auto exposure measures, in fractions of it")


class Oak4SensorSettings(StreamSettings):
    """The OAK4's color sensor: the video it makes, the size it delivers on each link, its exposure and its color."""
    resolution:    Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, block=True, description="Delivered size on USB; the sensor mode follows it")
    ethernet_resolution: Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Delivered size on Ethernet, which has less room")

    exposure:     Group[Oak4ExposureSettings] = Group(Oak4ExposureSettings, description="The sensor's exposure")
    color:        Group[ColorSettings]        = Group(ColorSettings, description="The sensor's white balance and image")


class Oak4DeviceSettings(BaseSettings):
    """The OAK4 to open and the link to reach it on, and what it reports of its load and its link: its verdict on the
    link, green on the one asked for, amber on the other, gray while closed."""
    health:         Field[Verdict] = Field(Verdict.GREY, access=Field.DISPLAY, widget=Widget.status,
                                           description="On the link asked for; amber on the other, gray while closed")
    device_id:      Field[str]   = Field("", access=Field.INIT, description="Device ID: the OAK4's serial or IP; empty opens the first OAK4 found")
    link:           Field[CameraLink] = Field(CameraLink.USB, access=Field.INIT, description="Link to the PC; the other one is used when this one is missing")
    link_used:      Field[str]   = Field("", access=Field.DISPLAY, description="How the camera reaches the PC; empty while closed")
    cpu:            Field[float] = Field(0.0, access=Field.DISPLAY, block=True, unit="%", description="Camera CPU use, all cores")
    memory:         Field[float] = Field(0.0, access=Field.DISPLAY, unit="%", description="Camera memory in use")
    temperature:    Field[float] = Field(0.0, access=Field.DISPLAY, unit="°C", description="Camera chip temperature, average")


class Oak4ReprojectionSettings(BaseSettings):
    """How the OAK4's color frame is straightened, in the order the frame takes them: turned, aimed, corrected for the
    IMU's tilt and roll, and the straight image mirrored."""
    rotation:       Field[Rotation] = Field(Rotation.DEG_0, access=Field.INIT, description="Camera turned about its lens axis (°)")
    view_tilt:      Field[float] = Field(0.0, access=Field.INIT, description="Where the straight image looks (°), positive = up")
    tilt_correction: Field[bool] = Field(True, access=Field.INIT,
                                         description="Straighten the frames for the IMU's tilt and roll; off: the view at view_tilt, roll 0")
    mirror:         Field[bool]  = Field(False, access=Field.INIT, description="Mirror the straight image left to right")


class DepthSettings(StreamSettings):
    """The camera's depth: the stream it makes and its filters, live. A pixel that fails a filter reads 0, no
    depth."""
    confidence:    Field[int]   = Field(125, min=DEPTH_SCORE_RANGE[0], max=DEPTH_SCORE_RANGE[1], widget=Widget.slider, block=True, description="Drops depth the model is less sure of than this")
    edge:           Field[int]   = Field(10, min=DEPTH_SCORE_RANGE[0], max=DEPTH_SCORE_RANGE[1], widget=Widget.slider, description="Drops pixels with an edge magnitude below this")
    temporal_filter: Field[bool] = Field(False, description="Average depth over time", block=True)
    temporal_alpha: Field[float] = Field(0.4, min=0.0, max=1.0, widget=Widget.slider, description="Weight of the new frame; lower smooths more")
    temporal_delta: Field[int]   = Field(100, min=DEPTH_SCORE_RANGE[0], max=DEPTH_SCORE_RANGE[1], widget=Widget.slider, description="Disparity change above which a pixel is not averaged")
    near:           Field[float] = Field(0.0, min=0.0, max=FAR_LIMIT_M, step=0.05, widget=Widget.slider, description="Drops depth nearer than this (m)", block=True)
    far:            Field[float] = Field(FAR_LIMIT_M, min=0.0, max=FAR_LIMIT_M, step=0.05, widget=Widget.slider, description="Drops depth further than this (m); at the top, no limit")


class Oak4CameraSettings(RigCameraSettings):
    """One OAK4 camera: a rig camera's settings; the lens is the unit's own, off its calibration. It delivers color
    video off its IMX586."""
