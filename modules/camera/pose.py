"""A player's pose crop as the camera cuts it, and the poses its pose model found in a frame."""

from dataclasses import dataclass, field

import numpy as np

from modules.utils import Rect


@dataclass(frozen=True)
class CameraCrop:
    """A player's pose crop as the camera cuts it: the player's slot, the device tracker's id, and the crop's box,
    normalized to the frame."""
    track_id: int
    device_id: int
    box: Rect


@dataclass(frozen=True)
class CameraPose:
    """A player's pose as the camera's pose model found it in the player's crop: the player's slot, the points and the
    crop's box; of a frame whose poses were lost, NaN points and no box."""
    track_id: int
    keypoints: np.ndarray                   # float32 (17, 3), COCO: x and y normalized to the frame, and the score
    box: Rect | None                        # normalized to the frame


@dataclass(frozen=True)
class CameraPoses:
    """A camera's poses of one frame, as one message; one for every frame, empty with nobody in it."""
    cam_id: int
    timestamp: float                        # its frame's capture, as `CameraFrame.timestamp`
    poses: list[CameraPose]
    straightened: bool = field(kw_only=True)    # as the tracklets'
