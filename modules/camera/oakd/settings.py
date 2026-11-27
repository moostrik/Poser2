"""One OAK-D camera's settings: the contract's `RigCameraSettings` plus what shapes its pipeline and the sensor
controls. Pure data; `oak_device`'s controls write the sensor fields to the device."""

from .. import RigCameraSettings, CameraResolution, Projection, ReprojectionPlacement
from ..oak_device import SensorSettings, ColorSensorSettings, IrLightSettings
from modules.settings import Field, Group


class OakCameraSettings(RigCameraSettings):
    """One OAK-D camera: the rig camera's settings, what shapes its pipeline and its mount; the sensor controls in
    their own groups."""

    # Initial settings
    device_id:      Field[str]   = Field("", access=Field.INIT, description="Camera device ID (MxID)")
    color:          Field[bool]  = Field(True, access=Field.INIT, newline=True, description="Color camera (False = mono)")
    square:         Field[bool]  = Field(True, access=Field.INIT, description="Square frame (False = wide), with the detector made for it")
    resolution:     Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Sensor mode. P1080 and P2160 are color only; mono falls back to P800")
    model_path:     Field[str]   = Field("data/models", access=Field.INIT, description="Folder of the camera's model files")
    # The OAK-D straightens on the device only; its default is the panorama.
    projection:     Field[Projection] = Field(Projection.CYLINDRICAL, access=Field.INIT,
                                         description="Straight image: CYLINDRICAL, a column a bearing; PERSPECTIVE, straight lines straight")
    reprojection_placement: Field[ReprojectionPlacement] = Field(ReprojectionPlacement.DEVICE, access=Field.INIT,
                                         description="Where the frame is straightened: DEVICE only, its warp")
    clip_warp:      Field[bool]  = Field(False, access=Field.INIT,
                                         description="Run recorded clips through the warp, at view_tilt; only for raw (unwarped) clips")

    # Two values arrive shared from the camera group and are relayed one level further into their groups, so the
    # panel shows them with the rest of their controls. Invisible here: they are plumbing, not a second copy to set.
    auto_exposure:  Field[bool]  = Field(True, visible=False, description="Relayed to sensor.auto_exposure")
    flood_light:    Field[float] = Field(0.0, min=0.0, max=1.0, visible=False, description="Relayed to ir_lights.flood_light")

    sensor:       Group[SensorSettings]      = Group(SensorSettings, share=[auto_exposure])
    color_sensor: Group[ColorSensorSettings] = Group(ColorSensorSettings)
    ir_lights:    Group[IrLightSettings]     = Group(IrLightSettings, share=[flood_light])
