"""The settings both OAK cameras have and mean the same on: the rig camera's, the device to open and its model files."""

from .. import RigCameraSettings
from modules.settings import Field


class OakDeviceSettings(RigCameraSettings):
    """An OAK camera: the rig camera's settings, the device to open and the folder of its model files."""
    device_id:      Field[str]   = Field("", access=Field.INIT, description="Device ID: the OAK-D's MxID, the OAK4's serial or IP; empty opens the first OAK4 found")
    model_path:     Field[str]   = Field("data/models", access=Field.INIT, description="Folder of the camera's model files")
