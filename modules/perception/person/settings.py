from modules.settings import BaseSettings, Field, Group

from ..runner import ScheduledRunnerSettings


class PersonDetectorSettings(BaseSettings):
    """The PC's person detector: its two thresholds and its run."""

    confidence:  Field[float] = Field(0.5, min=0.0, max=1.0, step=0.05, description="Minimum person score")
    overlap:     Field[float] = Field(0.5, min=0.0, max=1.0, step=0.05, description="Boxes overlapping more than this (IoU) are one person")
    runner:      Group[ScheduledRunnerSettings] = Group(ScheduledRunnerSettings, description="The detector's run")
