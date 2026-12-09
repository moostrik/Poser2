"""WarpSettings: a device warp's calibration, a group an app's camera class adds when its warp runs on the device."""

from modules.settings import BaseSettings, Field, Widget


class WarpSettings(BaseSettings):
    """A device warp's calibration: Straighten, and the IMU's raw reading it took, before the IMU's zero offset and
    holding the rotation; 0 and 0 until it is pressed."""
    straighten:      Field[bool]  = Field(False, widget=Widget.button,
                                          description="Rebuild the warp from the current IMU reading (reopens the camera)")
    tilt_calibrated: Field[float] = Field(0.0, description="Up-tilt (°) the device warp undoes, from the IMU at Straighten")
    roll_calibrated: Field[float] = Field(0.0, description="Roll (°) the device warp undoes, from the IMU at Straighten, the rotation held")
