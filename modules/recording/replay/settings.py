"""The settings of a replay camera of its own: what a played recording says of itself, where no live camera's groups
take it (smile's -sim)."""

from modules.camera import ImuReadoutSettings, SourceSettings, StreamSettings
from modules.settings import Group


class ReplayCameraSettings(SourceSettings):
    """A replay camera's verdict, whether it plays, its video's rate and latency, and its recorded tilt and roll."""
    sensor:         Group[StreamSettings] = Group(StreamSettings, description="The recording's video")
    imu:            Group[ImuReadoutSettings] = Group(ImuReadoutSettings, description="The recording's tilt and roll")
