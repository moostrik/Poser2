"""The stages of the app that can drop, in chain order: the order of the panel's drops (PANEL.md)."""

STAGES: tuple[str, ...] = (
    'Player frames',
    'Camera',
    'SerialUploader',
    'PerCamTracker',
    'Inference',
    'CropExtractor',
    'CameraCropJoin',
    'PoseEstimator',
    'Recorded poses',
    'CameraPoseJoin',
    'Segmenter',
    'PersonDetector',
    'InferenceFrameJoin',
    'PosePipeline',
    'Board inference frames',
    'RecordingJoin',
    'Recorder captures',
    'Screen recorder frames',
)
