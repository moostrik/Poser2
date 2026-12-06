"""One OAK-D camera's settings: an OAK's (`oak_device.OakDeviceSettings`) plus what shapes its pipeline and its
sensor, mono (`OakSensorSettings`) or color (`OakColorSensorSettings`, which an app's camera class declares as its
`sensor` for color cameras). Pure data; `oak_device`'s controls write the sensor fields to the device."""

from enum import IntEnum

from .. import CameraResolution, Rotation
from ..oak_device import ColorSensorSettings, OakDeviceSettings, SensorSettings, IrLightSettings
from modules.settings import BaseSettings, Field, Group, Widget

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


class OakSensorSettings(SensorSettings):
    """The OAK-D's sensor's settings: its exposure and ISO ranges."""
    exposure:       Field[int]  = Field(EXPOSURE_RANGE[0], min=EXPOSURE_RANGE[0], max=EXPOSURE_RANGE[1], widget=Widget.slider, description="Exposure (µs)")
    iso:            Field[int]  = Field(ISO_RANGE[0], min=ISO_RANGE[0], max=ISO_RANGE[1], widget=Widget.slider, description="ISO")


class OakColorSensorSettings(OakSensorSettings, ColorSensorSettings):
    """The OAK-D's color sensor's settings: its exposure and ISO ranges, its white balance and image controls."""


class OakCameraSettings(OakDeviceSettings):
    """One OAK-D camera: an OAK's settings and its sensor mode; the sensor controls in their own
    groups. Its sensor group's kind says which sensor gives the video: a color one the color sensor, else the mono
    one."""

    # Initial settings
    resolution:     Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, block=True, description="Sensor mode. P1080 and P2160 are color only; a mono camera refuses them")

    sensor:       Group[OakSensorSettings]   = Group(OakSensorSettings, description="The sensor's exposure")
    ir_lights:    Group[IrLightSettings]     = Group(IrLightSettings, description="The device's IR lights")
