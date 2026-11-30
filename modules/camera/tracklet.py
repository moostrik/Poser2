"""A tracklet as a camera reports it: the device's own track of one player in one camera's frame."""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from modules.utils import Rect


class TrackingStatus(Enum):
    """The state of a track, as the device's tracker reports it and as the host trackers carry it on."""
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


@dataclass(frozen=True)
class CameraTracklet:
    """What a camera's own tracker says about one player in one frame."""
    cam_id: int
    id: int                                 # the device tracker's id
    status: TrackingStatus
    roi: Rect                               # normalized to the frame
    age: int                                # frames
    timestamp: float                        # its frame's capture, as `CameraFrame.timestamp`
    keypoints: np.ndarray | None = None     # with a pose model on the camera: float32 (17, 3), COCO, x y normalized, score
    track_id: int | None = None             # with a camera that picks its players: the player's slot; None for nobody's


@dataclass(frozen=True)
class CameraTracklets:
    """A camera's tracklets of one frame, as one message: what a tracklet callback gets."""
    cam_id: int
    timestamp: float                        # its frame's capture, as each tracklet's
    tracklets: list[CameraTracklet]         # may be empty: no player is a message too
    arrival: float | None = None            # its hand-over; None where `timestamp` is it
    straightened: bool = False              # in the frame as the uploader makes it, straightened and mirrored


@dataclass(frozen=True)
class CameraCrop:
    """A player's pose crop as the camera cuts it: the player's slot and the crop's box, normalized to the frame."""
    track_id: int
    box: Rect


@dataclass(frozen=True)
class CameraCrops:
    """A camera's pose crops of one frame, as one message, which comes ahead of their points."""
    cam_id: int
    timestamp: float                        # its frame's capture, as `CameraFrame.timestamp`
    crops: list[CameraCrop] | None          # empty with nobody in the frame; None for a frame the camera does not pose
