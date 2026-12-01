"""The stages of the app that can drop, in chain order: the order of the panel's drops (PANEL.md)."""

STAGES: tuple[str, ...] = (
    'Player frames',
    'Camera',
    'CameraSync frame_sync',
    'BatchUploader',
    'PanoramicTracker',
    'TrackerJournal',
    'CameraSync tracklet_sync',
    'Perception',
    'CropExtractor',
    'PoseEstimator',
    'PersonDetector',
    'PosePipeline',
    'RecordingJoin',
    'Recorder captures',
    'Screen recorder frames',
)
