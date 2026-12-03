"""What both OAKs' detectors and trackers run with: the detector's settings and the label they track."""

from modules.settings import BaseSettings, Field

TRACKER_PERSON_LABEL: int = 0


class CameraPersonDetectorSettings(BaseSettings):
    """The camera's person detector: its two thresholds."""

    confidence:  Field[float] = Field(0.5, min=0.0, max=1.0, step=0.05, description="Minimum person score")
    overlap:     Field[float] = Field(0.5, min=0.0, max=1.0, step=0.05, description="Boxes overlapping more than this (IoU) are one person")
