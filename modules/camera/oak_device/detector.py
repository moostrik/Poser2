"""What both OAKs' detectors and trackers run with: the thresholds and the label they track."""

DETECTOR_CONFIDENCE_THRESHOLD: float = 0.5  # the first model of every chain, a pose model included
DETECTOR_OVERLAP_THRESHOLD: float = 0.5
TRACKER_PERSON_LABEL: int = 0
