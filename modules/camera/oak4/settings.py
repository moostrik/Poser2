"""One OAK4 camera's settings: a rig camera's plus what shapes its pipeline and the sensor controls; the device
(`Oak4DeviceSettings`), the reprojection (`Oak4ReprojectionSettings`), the depth (`DepthSettings`) and the IR lights
(`oak_device.IrLightSettings`), groups an app's camera class adds, the last two when it uses depth. Pure data;
`Oak4DeviceReadout`, `Oak4SensorControl`, `IrLightControl` and `DepthControl` write them."""

from .. import CameraResolution, RigCameraSettings, Rotation, StreamSettings
from ..oak_device import ColorSensorSettings
from modules.settings import BaseSettings, Field, Group, Widget
from modules.utils import Verdict

from .device import CameraLink
from .sensor import EXPOSURE_RANGE, ISO_RANGE, DEPTH_SCORE_RANGE, FAR_LIMIT_M


class Oak4SensorSettings(ColorSensorSettings):
    """The color sensor's settings on the OAK4: its IMX586's exposure and ISO ranges, the highest ISO auto exposure
    may use, its white balance and image controls."""
    exposure:       Field[int]  = Field(EXPOSURE_RANGE[0], min=EXPOSURE_RANGE[0], max=EXPOSURE_RANGE[1], widget=Widget.slider, description="Exposure (µs)")
    iso:            Field[int]  = Field(ISO_RANGE[0], min=ISO_RANGE[0], max=ISO_RANGE[1], widget=Widget.slider, description="ISO")
    auto_iso_limit: Field[int]  = Field(ISO_RANGE[1], min=ISO_RANGE[0], max=ISO_RANGE[1], widget=Widget.slider, description="Highest ISO auto exposure may use")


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
    """One OAK4 camera: a rig camera's settings and what shapes its pipeline; the lens is the unit's own, off its
    calibration. It delivers color video off its IMX586."""
    resolution:    Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, block=True, description="Delivered size on USB; the sensor mode follows it")
    ethernet_resolution: Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Delivered size on Ethernet, which has less room")

    sensor:       Group[Oak4SensorSettings]  = Group(Oak4SensorSettings, description="The color sensor's exposure, white balance and image")
