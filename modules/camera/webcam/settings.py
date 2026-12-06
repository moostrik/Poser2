"""A webcam's settings: the contract's `SourceSettings`, its rotation and mirror, and its sensor's video."""

from .. import Rotation, SourceSettings, StreamSettings
from modules.settings import Field, Group


class WebcamCameraSettings(SourceSettings):
    """A webcam: what every camera says of itself, its rotation and mirror, and its sensor's video, which has no
    requested rate and no latency."""
    rotation:       Field[Rotation] = Field(Rotation.DEG_0, access=Field.INIT, block=True, description="Camera turned about its lens axis (°)")
    mirror:         Field[bool]  = Field(False, access=Field.INIT, description="Mirror the straight image left to right")
    sensor:         Group[StreamSettings] = Group(StreamSettings, description="The sensor's video")
