from modules.camera import StreamSettings
from modules.settings import BaseSettings, Field, Group

from ..runner import ScheduledRunnerSettings


class PersonDetectorSettings(BaseSettings):
    """The PC's person detector: its two thresholds, its run and its detections' readout."""

    confidence:  Field[float] = Field(0.5, min=0.0, max=1.0, step=0.05, description="Minimum person score")
    overlap:     Field[float] = Field(0.5, min=0.0, max=1.0, step=0.05, description="Boxes overlapping more than this (IoU) are one person")
    runner:      Group[ScheduledRunnerSettings] = Group(ScheduledRunnerSettings, description="The detector's run")
    detections:  Group[StreamSettings] = Group(StreamSettings, description="The detections' rate and latency")
