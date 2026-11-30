"""One OAK4 camera's settings: an OAK's (`oak_device.OakDeviceSettings`) plus what shapes its pipeline and the
sensor controls; the depth (`DepthSettings`), a group an app's camera class adds when it uses depth. Pure data;
`Oak4SensorControl`, `IrLightControl` and `DepthControl` write them to the device."""

from .. import CameraResolution
from ..oak_device import OakDeviceSettings, SensorSettings, ColorSensorSettings, IrLightSettings
from modules.pose import PoseModel
from modules.settings import BaseSettings, Field, Group, Widget

from .device import CameraLink
from .sensor import DepthModel, EXPOSURE_RANGE, ISO_RANGE, DEPTH_SCORE_RANGE, FAR_LIMIT_M


class Oak4SensorSettings(SensorSettings):
    """The color sensor's settings on the OAK4: its IMX586's exposure and ISO ranges, and the highest ISO auto exposure
    may use."""
    exposure:       Field[int]  = Field(EXPOSURE_RANGE[0], min=EXPOSURE_RANGE[0], max=EXPOSURE_RANGE[1], access=Field.READWRITE, widget=Widget.slider, description="Exposure (µs)", newline=True)
    iso:            Field[int]  = Field(ISO_RANGE[0], min=ISO_RANGE[0], max=ISO_RANGE[1], access=Field.READWRITE, widget=Widget.slider, description="ISO")
    auto_iso_limit: Field[int]  = Field(ISO_RANGE[1], min=ISO_RANGE[0], max=ISO_RANGE[1], widget=Widget.slider, description="Highest ISO auto exposure may use")


class DepthSettings(BaseSettings):
    """The camera's Neural Depth: its size, and its filters, live. A pixel that fails a filter reads 0, no depth. A
    camera given this group delivers depth."""
    depth_model:    Field[DepthModel] = Field(DepthModel.NEURAL_480, access=Field.INIT, description="Neural Depth size on the camera; larger is sharper and slower")
    confidence:    Field[int]   = Field(125, min=DEPTH_SCORE_RANGE[0], max=DEPTH_SCORE_RANGE[1], widget=Widget.slider, description="Drops depth the model is less sure of than this")
    edge:           Field[int]   = Field(10, min=DEPTH_SCORE_RANGE[0], max=DEPTH_SCORE_RANGE[1], widget=Widget.slider, description="Drops pixels with an edge magnitude below this")
    temporal_filter: Field[bool] = Field(False, widget=Widget.switch, description="Average depth over time", newline=True)
    temporal_alpha: Field[float] = Field(0.4, min=0.0, max=1.0, widget=Widget.slider, description="Weight of the new frame; lower smooths more")
    temporal_delta: Field[int]   = Field(100, min=DEPTH_SCORE_RANGE[0], max=DEPTH_SCORE_RANGE[1], widget=Widget.slider, description="Disparity change above which a pixel is not averaged")
    near:           Field[float] = Field(0.0, min=0.0, max=FAR_LIMIT_M, step=0.05, widget=Widget.slider, description="Drops depth nearer than this (m)", newline=True)
    far:            Field[float] = Field(FAR_LIMIT_M, min=0.0, max=FAR_LIMIT_M, step=0.05, widget=Widget.slider, description="Drops depth further than this (m); at the top, no limit")


class Oak4CameraSettings(OakDeviceSettings):
    """One OAK4 camera: an OAK's settings and what shapes its pipeline; `fov`, for a CYLINDRICAL strip,
    shapes only the grey frame's warp; the lens is the unit's own, off its calibration."""
    link:          Field[CameraLink] = Field(CameraLink.USB, access=Field.INIT, description="Link to the PC; the other one is used when this one is missing")
    color:          Field[bool]  = Field(True, access=Field.INIT, newline=True, description="Color frames (False = grey off the same sensor)")
    resolution:    Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Delivered size on USB; the sensor mode follows it")
    ethernet_resolution: Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Delivered size on Ethernet, which has less room")
    pose_model:    Field[PoseModel] = Field(PoseModel.RTMPOSE_L, access=Field.INIT, description="Pose model of the TWO_MODELS chain")

    sensor:       Group[Oak4SensorSettings]  = Group(Oak4SensorSettings)
    color_sensor: Group[ColorSensorSettings] = Group(ColorSensorSettings)
    ir_lights:    Group[IrLightSettings]     = Group(IrLightSettings)
