"""The stages of the app that can drop, in chain order: the order of the panel's drops (PANEL.md)."""

STAGES: tuple[str, ...] = (
    'Player frames',
    'Camera',
    'CameraSync frame_sync',
    'BatchUploader',
    'PerCamTracker',
    'CameraSync tracklet_sync',
    'Perception',
    'CropExtractor',
    'PoseEstimator',
    'Segmenter',
    'PersonDetector',
    'PerceptionFrameJoin',
    'PosePipeline',
    'RecordingJoin',
    'Recorder captures',
    'Screen recorder frames',
)
