"""One OAK-D camera's settings: an OAK's (`oak_device.OakDeviceSettings`) plus what shapes its pipeline and its
sensor, mono (`OakSensorSettings`) or color (`OakColorSensorSettings`, which an app's camera class declares as its
`sensor` for color cameras). Pure data; `oak_device`'s controls write the sensor fields to the device."""

from enum import IntEnum

from .. import CameraResolution, Projection
from ..oak_device import ColorSensorSettings, OakDeviceSettings, SensorSettings, IrLightSettings
from modules.settings import Field, Group, Widget

from .sensor import EXPOSURE_RANGE, ISO_RANGE


class ReprojectionPlacement(IntEnum):
    """Where the OAK-D's frame is straightened: on the camera, as a device mesh, or on the PC, as a GPU grid in the
    uploader."""
    CAMERA = 0
    PC = 1


class OakSensorSettings(SensorSettings):
    """The OAK-D's sensor's settings: its exposure and ISO ranges."""
    exposure:       Field[int]  = Field(EXPOSURE_RANGE[0], min=EXPOSURE_RANGE[0], max=EXPOSURE_RANGE[1], widget=Widget.slider, description="Exposure (µs)")
    iso:            Field[int]  = Field(ISO_RANGE[0], min=ISO_RANGE[0], max=ISO_RANGE[1], widget=Widget.slider, description="ISO")


class OakColorSensorSettings(OakSensorSettings, ColorSensorSettings):
    """The OAK-D's color sensor's settings: its exposure and ISO ranges, its white balance and image controls."""


class OakCameraSettings(OakDeviceSettings):
    """One OAK-D camera: an OAK's settings, what shapes its pipeline and its mount; the sensor controls in their own
    groups. Its sensor group's kind says which sensor gives the video: a color one the color sensor, else the mono
    one."""

    # Initial settings
    square:         Field[bool]  = Field(True, access=Field.INIT, block=True, description="Square frame (False = wide), with the detector made for it")
    resolution:     Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Sensor mode. P1080 and P2160 are color only; a mono camera refuses them")
    # Its defaults: straightened on the device, as a panorama.
    projection:     Field[Projection] = Field(Projection.CYLINDRICAL, access=Field.INIT,
                                         description="Straight image: CYLINDRICAL, a column a bearing; PERSPECTIVE, straight lines straight")
    reprojection_placement: Field[ReprojectionPlacement] = Field(ReprojectionPlacement.CAMERA, access=Field.INIT,
                                         description="Where the frame is straightened: CAMERA, its warp; PC, the uploader")
    model_path:     Field[str]   = Field("data/models", access=Field.INIT, description="Folder of the camera's model files")

    sensor:       Group[OakSensorSettings]   = Group(OakSensorSettings, description="The sensor's exposure")
    ir_lights:    Group[IrLightSettings]     = Group(IrLightSettings, description="The device's IR lights")
