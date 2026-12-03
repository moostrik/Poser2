"""A tracklet as a camera reports it: the device's own track of one player in one camera's frame."""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from modules.utils import Rect


class TrackingStatus(Enum):
    """The state of a track, as the device's tracker reports it and as the host trackers carry it on."""
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


LOST_TIME: float = 2.0          # s a lost track is kept, by the camera's tracker and the PC's alike


@dataclass(frozen=True)
class CameraTracklet:
    """What a camera's own tracker says about one player in one frame."""
    cam_id: int
    id: int                                 # the device tracker's id
    status: TrackingStatus
    roi: Rect                               # normalized to the frame
    age: int                                # frames
    timestamp: float                        # its frame's capture, as `CameraFrame.timestamp`
    track_id: int | None = None             # with a camera that picks its players: the player's slot; None for nobody's


@dataclass(frozen=True)
class CameraTracklets:
    """A camera's tracklets of one frame, as one message: what a tracklet callback gets."""
    cam_id: int
    timestamp: float                        # its frame's capture, as each tracklet's
    tracklets: list[CameraTracklet]         # may be empty: no player is a message too
    arrival: float | None = None            # its hand-over; None where `timestamp` is it
    straightened: bool = field(kw_only=True)    # in the straight image, else in the image as the sensor took it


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


NO_SLOT: int = 255                          # a mask's pixel that shows no picked player


@dataclass(frozen=True)
class CameraMasks:
    """A camera's player masks of one frame, as one message; one for every frame its detector ran on."""
    cam_id: int
    timestamp: float                        # its frame's capture, as `CameraFrame.timestamp`
    image: np.ndarray | None                # uint8 (h, w) over the frame: each pixel the slot of the player it shows, `NO_SLOT` none; None without a mask
    slots: frozenset[int]                   # the players found in the frame
    straightened: bool = field(kw_only=True)    # as the tracklets'


@dataclass(frozen=True)
class CameraPoses:
    """A camera's poses of one frame, as one message; one for every frame, empty with nobody in it."""
    cam_id: int
    timestamp: float                        # its frame's capture, as `CameraFrame.timestamp`
    poses: list[CameraPose]
    straightened: bool = field(kw_only=True)    # as the tracklets'
