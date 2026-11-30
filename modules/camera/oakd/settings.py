"""One OAK-D camera's settings: an OAK's (`oak_device.OakDeviceSettings`) plus what shapes its pipeline and the
sensor controls; a color camera's own controls (`ColorSensorSettings`), a group an app's camera class adds when its
cameras are color. Pure data; `oak_device`'s controls write the sensor fields to the device."""

from .. import CameraResolution, ModelChain, Projection, ReprojectionPlacement
from ..oak_device import OakDeviceSettings, SensorSettings, IrLightSettings
from modules.settings import Field, Group, Widget

from .sensor import EXPOSURE_RANGE, ISO_RANGE


class OakSensorSettings(SensorSettings):
    """The OAK-D's sensor's settings: its exposure and ISO ranges."""
    exposure:       Field[int]  = Field(EXPOSURE_RANGE[0], min=EXPOSURE_RANGE[0], max=EXPOSURE_RANGE[1], access=Field.READWRITE, widget=Widget.slider, description="Exposure (µs)", newline=True)
    iso:            Field[int]  = Field(ISO_RANGE[0], min=ISO_RANGE[0], max=ISO_RANGE[1], access=Field.READWRITE, widget=Widget.slider, description="ISO")


class OakCameraSettings(OakDeviceSettings):
    """One OAK-D camera: an OAK's settings, what shapes its pipeline and its mount; the sensor controls in their own
    groups."""

    # Initial settings
    color:         Field[bool]  = Field(True, access=Field.INIT, newline=True, description="Color camera (False = mono)")
    square:         Field[bool]  = Field(True, access=Field.INIT, description="Square frame (False = wide), with the detector made for it")
    resolution:     Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Sensor mode. P1080 and P2160 are color only; a mono camera refuses them")
    # Its defaults: straightened on the device, as a panorama.
    projection:     Field[Projection] = Field(Projection.CYLINDRICAL, access=Field.INIT,
                                         description="Straight image: CYLINDRICAL, a column a bearing; PERSPECTIVE, straight lines straight")
    reprojection_placement: Field[ReprojectionPlacement] = Field(ReprojectionPlacement.CAMERA, access=Field.INIT,
                                         description="Where the frame is straightened: CAMERA, its warp; PC, the uploader")
    model_chain:    Field[ModelChain] = Field(ModelChain.DETECTOR, access=Field.INIT, description="Models on the camera: none, or a detector")

    # Two values arrive shared from the camera group and are relayed one level further into their groups, so the
    # panel shows them with the rest of their controls. Invisible here: they are plumbing, not a second copy to set.
    auto_exposure:  Field[bool]  = Field(True, visible=False, description="Relayed to sensor.auto_exposure")
    flood_light:    Field[float] = Field(0.0, min=0.0, max=1.0, visible=False, description="Relayed to ir_lights.flood_light")

    sensor:       Group[OakSensorSettings]   = Group(OakSensorSettings, share=[auto_exposure])
    ir_lights:    Group[IrLightSettings]     = Group(IrLightSettings, share=[flood_light])
