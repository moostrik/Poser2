"""The settings both OAK cameras have and mean the same on: the rig camera's, the device to open and its model files;
and the device warp's calibration (`WarpSettings`), a group an app's camera class adds when its warp runs on the
device."""

from .. import RigCameraSettings
from modules.settings import BaseSettings, Field, Widget


class OakDeviceSettings(RigCameraSettings):
    """An OAK camera: the rig camera's settings, the device to open and the folder of its model files."""
    device_id:      Field[str]   = Field("", access=Field.INIT, description="Device ID: the OAK-D's MxID, the OAK4's serial or IP; empty opens the first OAK4 found")
    model_path:     Field[str]   = Field("data/models", access=Field.INIT, description="Folder of the camera's model files")


class WarpSettings(BaseSettings):
    """A device warp's calibration: Straighten, and the IMU's raw reading it took, the roll before `roll_offset` and
    holding the rotation; 0 and 0 until it is pressed."""
    straighten:      Field[bool]  = Field(False, widget=Widget.button,
                                          description="Rebuild the warp from the current IMU reading (reopens the camera)")
    tilt_calibrated: Field[float] = Field(0.0, access=Field.READWRITE,
                                          description="Up-tilt (°) the device warp undoes, from the IMU at Straighten")
    roll_calibrated: Field[float] = Field(0.0, access=Field.READWRITE,
                                          description="Roll (°) the device warp undoes, from the IMU at Straighten, the rotation held")
