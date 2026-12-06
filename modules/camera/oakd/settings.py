"""One OAK-D camera's settings: a rig camera's and its IR lights; the device (`OakDeviceSettings`), the sensor, mono
(`OakSensorSettings`) or color (`OakColorSensorSettings`), and the reprojection (`OakReprojectionSettings`), groups an
app's camera class adds. Pure data; the camera writes the device's readings, `OakExposureControl` the exposure,
`oak_device`'s controls the color and the IR lights."""

from enum import IntEnum

from .. import CameraResolution, RigCameraSettings, Rotation, StreamSettings
from ..oak_device import AntiBanding, COMPENSATION_RANGE, ColorSettings, IrLightSettings
from modules.settings import BaseSettings, Field, Group, Widget
from modules.utils import Rect

from .sensor import EXPOSURE_RANGE, ISO_RANGE


class ReprojectionPlacement(IntEnum):
    """Where the OAK-D's frame is straightened: on the camera, as a device mesh, or on the PC, as a GPU grid in the
    uploader."""
    CAMERA = 0
    PC = 1


class OakReprojectionSettings(BaseSettings):
    """How the OAK-D's frame is straightened, in the order the frame takes them: turned, aimed, corrected for the
    IMU's tilt and roll, and the straight image mirrored; the rows it is delivered at, and where it is straightened."""
    rotation:       Field[Rotation] = Field(Rotation.DEG_0, access=Field.INIT, description="Camera turned about its lens axis (°)")
    view_tilt:      Field[float] = Field(0.0, access=Field.INIT, description="Where the straight image looks (°), positive = up")
    tilt_correction: Field[bool] = Field(True, access=Field.INIT,
                                         description="Straighten the frames for the IMU's tilt and roll; off: the view at view_tilt, roll 0")
    mirror:         Field[bool]  = Field(False, access=Field.INIT, description="Mirror the straight image left to right")
    frame_height:   Field[int]   = Field(0, min=0, step=16, access=Field.INIT,
                                         description="Rows of a warped frame (px); 0 = the sensor mode's rows")
    reprojection_placement: Field[ReprojectionPlacement] = Field(ReprojectionPlacement.CAMERA, access=Field.INIT,
                                         description="Where the frame is straightened: CAMERA, its warp; PC, the uploader")


class OakExposureSettings(BaseSettings):
    """The OAK-D's sensor's exposure, in the order it is sent: what auto exposure works within, auto exposure, the
    manual values, each beside the one in use, and the part of the frame auto exposure measures. `exposure` and `iso`
    are the user's manual values, the `_used` fields what the sensor uses now."""
    anti_banding:   Field[AntiBanding] = Field(AntiBanding.MAINS_50_HZ, description="Mains flicker auto exposure avoids")
    exposure_compensation: Field[int] = Field(0, min=COMPENSATION_RANGE[0], max=COMPENSATION_RANGE[1], widget=Widget.slider, description="Auto exposure target, darker or brighter")
    auto_exposure:  Field[bool] = Field(True, block=True, description="Auto exposure")
    auto_exposure_lock: Field[bool] = Field(False, description="Hold auto exposure where it is now")
    exposure:       Field[int]  = Field(EXPOSURE_RANGE[0], min=EXPOSURE_RANGE[0], max=EXPOSURE_RANGE[1], widget=Widget.slider, description="Exposure (µs)")
    exposure_used:  Field[int]  = Field(0, access=Field.DISPLAY, saved=False, description="Exposure the sensor uses now (µs)")
    iso:            Field[int]  = Field(ISO_RANGE[0], min=ISO_RANGE[0], max=ISO_RANGE[1], widget=Widget.slider, description="ISO")
    iso_used:       Field[int]  = Field(0, access=Field.DISPLAY, saved=False, description="ISO the sensor uses now")
    exposure_region: Field[Rect] = Field(Rect(0.0, 0.0, 1.0, 1.0), min=0.0, max=1.0, block=True, description="Part of the delivered frame auto exposure measures, in fractions of it")


class OakSensorSettings(StreamSettings):
    """The OAK-D's mono sensor: the video it makes, its sensor mode and its exposure."""
    resolution:     Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, block=True, description="Sensor mode. P1080 and P2160 are color only; a mono camera refuses them")

    exposure:     Group[OakExposureSettings] = Group(OakExposureSettings, description="The sensor's exposure")


class OakColorSensorSettings(StreamSettings):
    """The OAK-D's color sensor: the video it makes, its sensor mode, its exposure and its color."""
    resolution:     Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, block=True, description="Sensor mode")

    exposure:     Group[OakExposureSettings] = Group(OakExposureSettings, description="The sensor's exposure")
    color:        Group[ColorSettings]       = Group(ColorSettings, description="The sensor's white balance and image")


class OakDeviceSettings(BaseSettings):
    """The OAK-D to open, and what it reports of its load and its link."""
    device_id:      Field[str]   = Field("", access=Field.INIT, description="Device ID: the OAK-D's MxID")
    link_used:      Field[str]   = Field("", access=Field.DISPLAY, description="How the camera reaches the PC; empty while closed")
    cpu:            Field[float] = Field(0.0, access=Field.DISPLAY, block=True, unit="%", description="Camera CPU use, all cores")
    memory:         Field[float] = Field(0.0, access=Field.DISPLAY, unit="%", description="Camera memory in use")
    temperature:    Field[float] = Field(0.0, access=Field.DISPLAY, unit="°C", description="Camera chip temperature, average")


class OakCameraSettings(RigCameraSettings):
    """One OAK-D camera: a rig camera's settings and its IR lights."""
    ir_lights:    Group[IrLightSettings]     = Group(IrLightSettings, description="The device's IR lights")
