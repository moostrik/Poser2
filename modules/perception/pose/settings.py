from modules.camera import StreamSettings
from modules.settings import BaseSettings, Field, Group

from ..runner import ScheduledRunnerSettings


class PoseDetectorSettings(BaseSettings):
    """The pose model's crop, the margin around each player's box (RTMPose's, 0.25 in MMPose), its run and its poses'
    readout."""

    padding: Field[float] = Field(0.25, min=0.0, max=1.0, step=0.05, description="Margin added around the box before cropping (fraction of the box)")
    runner:  Group[ScheduledRunnerSettings] = Group(ScheduledRunnerSettings, description="The pose model's run")
    poses:   Group[StreamSettings] = Group(StreamSettings, description="The pose sets' rate and latency")
