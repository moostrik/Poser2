"""A webcam's settings: the contract's `CameraSettings` and its sensor's video."""

from .. import CameraSettings, StreamSettings
from modules.settings import Group


class WebcamCameraSettings(CameraSettings):
    """A webcam: the camera's settings and its sensor's video, which has no requested rate and no latency."""
    sensor:         Group[StreamSettings] = Group(StreamSettings, description="The sensor's video")
