"""The stages of the app that can drop, in chain order: the order of the panel's drops (PANEL.md)."""

STAGES: tuple[str, ...] = (
    'Player frames',
    'Camera',
    'SerialUploader',
    'PerCamTracker',
    'Perception',
    'CropExtractor',
    'CameraCropJoin',
    'PoseEstimator',
    'Recorded poses',
    'CameraPoseJoin',
    'Segmenter',
    'PersonDetector',
    'PerceptionFrameJoin',
    'PosePipeline',
    'Board perception frames',
    'RecordingJoin',
    'Recorder captures',
    'Screen recorder frames',
)
