"""The stages of the app that can drop, in chain order: the order of the panel's drops (PANEL.md)."""

STAGES: tuple[str, ...] = (
    'Player frames',
    'Vimba camera',
    'Camera',
    'SerialUploader',
    'FaceDetector',
    'ClipSaver',
    'RecordingJoin',
    'Recorder captures',
)
