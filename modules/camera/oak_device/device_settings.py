"""The settings both OAK cameras have and mean the same on: the rig camera's, the device to open and its model files;
the device warp's calibration (`WarpSettings`), a group an app's camera class adds when its warp runs on the
device; and the IMU's alignment (`ImuAlignmentSettings`), a group an app's camera class adds to correct its unit's IMU."""

from .. import RigCameraReadings, RigCameraSettings
from modules.settings import BaseSettings, Field, Group, Widget


class OakReadings(RigCameraReadings):
    """What an OAK reports back about itself: the rig camera's, its load, its link and its factory calibration's field."""
    cpu:              Field[float] = Field(0.0, access=Field.READ, block=True, unit="%", description="Camera CPU use, all cores")
    memory:           Field[float] = Field(0.0, access=Field.READ, unit="%", description="Camera memory in use")
    temperature:      Field[float] = Field(0.0, access=Field.READ, unit="°C", description="Camera chip temperature, average")
    link:             Field[str]   = Field("", access=Field.READ, block=True, description="How the camera reaches the PC; empty while closed")
    fov_factory:      Field[float] = Field(float('nan'), access=Field.READ, block=True, description="Horizontal field (°) this unit's own calibration spans across the frame")


class OakDeviceSettings(RigCameraSettings):
    """An OAK camera: the rig camera's settings, the device to open and the folder of its model files."""
    device_id:      Field[str]   = Field("", access=Field.INIT, block=True, description="Device ID: the OAK-D's MxID, the OAK4's serial or IP; empty opens the first OAK4 found")
    model_path:     Field[str]   = Field("data/models", access=Field.INIT, description="Folder of the camera's model files")

    readings:       Group[OakReadings] = Group(OakReadings, description="What the camera reports back")


class WarpSettings(BaseSettings):
    """A device warp's calibration: Straighten, and the IMU's raw reading it took, before the IMU's alignment and
    holding the rotation; 0 and 0 until it is pressed."""
    straighten:      Field[bool]  = Field(False, widget=Widget.button,
                                          description="Rebuild the warp from the current IMU reading (reopens the camera)")
    tilt_calibrated: Field[float] = Field(0.0, access=Field.READWRITE,
                                          description="Up-tilt (°) the device warp undoes, from the IMU at Straighten")
    roll_calibrated: Field[float] = Field(0.0, access=Field.READWRITE,
                                          description="Roll (°) the device warp undoes, from the IMU at Straighten, the rotation held")


class ImuAlignmentSettings(BaseSettings):
    """What this unit's IMU reads when its camera is level, subtracted from every reading: the mount readout's live,
    the device warp's at its next open."""
    # No min/max, so the panel shows a number box: it is typed in or zeroed, never dragged.
    tilt: Field[float] = Field(0.0, description="Up-tilt (°) this unit's IMU reads when the camera is level")
    roll: Field[float] = Field(0.0, description="Roll (°) this unit's IMU reads when the camera is level")
