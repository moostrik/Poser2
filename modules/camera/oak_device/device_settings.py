"""The settings both OAK cameras have and mean the same on: the rig camera's, the device to open and its model files;
and the device warp's calibration (`WarpSettings`), a group an app's camera class adds when its warp runs on the
device."""

from .. import CameraResolution, RigCameraReadings, RigCameraSettings
from modules.settings import BaseSettings, Field, Group, Widget


class OakReadings(RigCameraReadings):
    """What an OAK reports back about itself: the rig camera's, its load, its link and its factory calibration's field."""
    cpu:              Field[float] = Field(0.0, access=Field.READ, block="", unit="%", description="Camera CPU use, all cores")
    memory:           Field[float] = Field(0.0, access=Field.READ, unit="%", description="Camera memory in use")
    temperature:      Field[float] = Field(0.0, access=Field.READ, unit="°C", description="Camera chip temperature, average")
    link:             Field[str]   = Field("", access=Field.READ, description="How the camera reaches the PC; empty while closed")
    fov_factory:      Field[float] = Field(float('nan'), access=Field.READ, block="", description="Horizontal field (°) this unit's own calibration spans across the frame")


class OakDeviceSettings(RigCameraSettings):
    """An OAK camera: the rig camera's settings, its frames' color and size, which each OAK describes, the device to
    open and the folder of its model files."""
    color:          Field[bool]  = Field(True, access=Field.INIT, description="Color frames (False = grey)")
    resolution:     Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT, description="Frame size")

    device_id:      Field[str]   = Field("", access=Field.INIT, block="Connection", advanced=True, description="Device ID: the OAK-D's MxID, the OAK4's serial or IP; empty opens the first OAK4 found")
    model_path:     Field[str]   = Field("data/models", access=Field.INIT, advanced=True, description="Folder of the camera's model files")

    readings:       Group[OakReadings] = Group(OakReadings, description="What the camera reports back")


class WarpSettings(BaseSettings):
    """A device warp's calibration: Straighten, and the IMU's raw reading it took, the roll before `roll_offset` and
    holding the rotation; 0 and 0 until it is pressed."""
    straighten:      Field[bool]  = Field(False, widget=Widget.button,
                                          description="Rebuild the warp from the current IMU reading (reopens the camera)")
    tilt_calibrated: Field[float] = Field(0.0, access=Field.READWRITE,
                                          description="Up-tilt (°) the device warp undoes, from the IMU at Straighten")
    roll_calibrated: Field[float] = Field(0.0, access=Field.READWRITE,
                                          description="Roll (°) the device warp undoes, from the IMU at Straighten, the rotation held")
