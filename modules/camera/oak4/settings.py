"""One OAK4 camera's settings: the contract's `RigCameraSettings` plus what shapes its pipeline, the
sensor controls and the depth controls. Pure data; `Oak4SensorControl`, `IrLightControl` and `DepthControl` write
them to the device."""

from .. import RigCameraSettings, CameraResolution
from ..oak_device import SensorSettings, ColorSensorSettings, IrLightSettings
from modules.settings import BaseSettings, Field, Group, Widget

from .device import CameraLink
from .sensor import DepthModel, EXPOSURE_RANGE, ISO_RANGE, DEPTH_SCORE_RANGE, FAR_LIMIT_M


class Oak4SensorSettings(SensorSettings):
    """The color sensor's settings on the OAK4: its IMX586's exposure and ISO ranges, and the highest ISO auto exposure
    may use, which depthai 2 cannot set."""
    exposure:       Field[int]  = Field(EXPOSURE_RANGE[0], min=EXPOSURE_RANGE[0], max=EXPOSURE_RANGE[1], access=Field.READWRITE, widget=Widget.slider, description="Exposure (µs)", newline=True)
    iso:            Field[int]  = Field(ISO_RANGE[0], min=ISO_RANGE[0], max=ISO_RANGE[1], access=Field.READWRITE, widget=Widget.slider, description="ISO")
    auto_iso_limit: Field[int]  = Field(ISO_RANGE[1], min=ISO_RANGE[0], max=ISO_RANGE[1], widget=Widget.slider, description="Highest ISO auto exposure may use")


class DepthSettings(BaseSettings):
    """Neural Depth's filters on the camera, live. A pixel that fails one reads 0, no depth."""
    confidence:     Field[int]   = Field(125, min=DEPTH_SCORE_RANGE[0], max=DEPTH_SCORE_RANGE[1], widget=Widget.slider, description="Drops depth the model is less sure of than this")
    edge:           Field[int]   = Field(10, min=DEPTH_SCORE_RANGE[0], max=DEPTH_SCORE_RANGE[1], widget=Widget.slider, description="Drops pixels with an edge magnitude below this")
    temporal_filter: Field[bool] = Field(False, widget=Widget.switch, description="Average depth over time", newline=True)
    temporal_alpha: Field[float] = Field(0.4, min=0.0, max=1.0, widget=Widget.slider, description="Weight of the new frame; lower smooths more")
    temporal_delta: Field[int]   = Field(100, min=DEPTH_SCORE_RANGE[0], max=DEPTH_SCORE_RANGE[1], widget=Widget.slider, description="Disparity change above which a pixel is not averaged")
    near:           Field[float] = Field(0.0, min=0.0, max=FAR_LIMIT_M, step=0.05, widget=Widget.slider, description="Drops depth nearer than this (m)", newline=True)
    far:            Field[float] = Field(FAR_LIMIT_M, min=0.0, max=FAR_LIMIT_M, step=0.05, widget=Widget.slider, description="Drops depth further than this (m); at the top, no limit")


class Oak4CameraSettings(RigCameraSettings):
    """One OAK4 camera: the rig camera's settings and what shapes its pipeline; `fov` and the lens shape only the
    grey frame's warp, a color frame brings its own lens."""
    device_id:      Field[str]   = Field("", access=Field.INIT, description="Camera device ID (serial, or its IP; empty = the first OAK4 found)")
    link:           Field[CameraLink] = Field(CameraLink.USB, access=Field.INIT, description="Link to the PC; the other one is used when this one is missing")
    color:          Field[bool]  = Field(True, access=Field.INIT, newline=True, description="Color frames (False = grey off the same sensor)")
    depth_model:    Field[DepthModel] = Field(DepthModel.OFF, access=Field.INIT, description="Neural Depth size on the camera; larger is sharper and slower")
    resolution:     Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Delivered size on USB; the sensor mode follows it")
    ethernet_resolution: Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Delivered size on Ethernet, which has less room")
    model_path:     Field[str]   = Field("data/models", access=Field.INIT, description="Folder of the camera's model files")

    sensor:       Group[Oak4SensorSettings]  = Group(Oak4SensorSettings)
    color_sensor: Group[ColorSensorSettings] = Group(ColorSensorSettings)
    ir_lights:    Group[IrLightSettings]     = Group(IrLightSettings)
    depth:        Group[DepthSettings]       = Group(DepthSettings)
