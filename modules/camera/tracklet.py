"""A tracklet as a camera reports it: the device's own track of one player in one camera's frame; and a player as a
tracker hands them on (`Tracklet`)."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Protocol, cast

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
    track_id: int | None = None             # with a camera that picks its players: the player's slot; None for nobody's


@dataclass(frozen=True)
class CameraTracklets:
    """A camera's tracklets of one frame, as one message: what a tracklet callback gets. A camera that picks its players
    adds the players it holds, made of its crop list (`CameraPlayers`): the message a tracker hands on."""
    cam_id: int
    timestamp: float                        # its frame's capture, as each tracklet's
    tracklets: list[CameraTracklet]         # may be empty: no player is a message too
    arrival: float | None = None            # its hand-over; None where `timestamp` is it
    straightened: bool = field(kw_only=True)    # in the straight image, else in the image as the sensor took it
    players: 'TrackletDict[None] | None' = field(default=None, kw_only=True)   # by slot; None from a camera that picks nobody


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


class TrackerAnnotation(Protocol):
    """What a tracker says about a tracklet beyond its box: its world azimuth (degrees) and where
    it stands in the tracked zone (0 near edge, 1 far edge, NaN without a reading)."""
    @property
    def world_angle(self) -> float: ...

    @property
    def zone_distance(self) -> float: ...


@dataclass(frozen=True)
class Tracklet[A: TrackerAnnotation | None]:
    """A player, as a tracker hands them on, the camera's own or one on the PC: what the camera reports
    (`CameraTracklet`), with the player's slot, timing and annotation `A`; its times are the frames' capture times."""
    cam_id: int
    track_id: int | None = field(default=None)   # the player slot; None while not on one
    world_id: int = field(default=-1)            # the identity in the panoramic store, never reused
    obs_id: int = field(default=-1)              # this observation's identity, assigned by a store

    timestamp: float = field(kw_only=True)     # the message this observation came with
    created_at: float = field(kw_only=True)
    last_active: float = field(kw_only=True)    # when the player was last detected (NEW/TRACKED)

    status: TrackingStatus = field(default=TrackingStatus.NEW)
    roi: Rect = field(default_factory=Rect)

    # A generic field's default cannot be typed before Python 3.13 (PEP 696)
    annotation: A = field(default=None)  # pyright: ignore[reportAssignmentType]
    device_id: int = field(default=-1)
    device_age: int = field(default=0)

    @property
    def is_lost(self) -> bool:
        return self.status == TrackingStatus.LOST

    @property
    def is_removed(self) -> bool:
        return self.status == TrackingStatus.REMOVED

    @property
    def is_active(self) -> bool:
        return self.status in (TrackingStatus.NEW, TrackingStatus.TRACKED)

    @property
    def age_in_seconds(self) -> float:
        """How long this player has been tracked (s)."""
        return self.last_active - self.created_at

    def is_expired(self, now: float, threshold: float) -> bool:
        """True when the tracklet has not been updated within `threshold` seconds of `now`, the
        time of the frame or tick that asks."""
        return (now - self.last_active) > threshold

    def annotated[B: TrackerAnnotation | None](self, annotation: B) -> 'Tracklet[B]':
        """This tracklet with `annotation`."""
        return cast('Tracklet[B]', replace(self, annotation=annotation))

    @staticmethod
    def from_camera(tracklet: CameraTracklet) -> 'Tracklet[None]':
        """The tracklet a camera reports, as the tracker takes it in."""
        return Tracklet(
            cam_id=tracklet.cam_id,
            track_id=tracklet.track_id,
            timestamp=tracklet.timestamp,
            created_at=tracklet.timestamp,
            last_active=tracklet.timestamp,
            status=tracklet.status,
            roi=tracklet.roi,
            device_id=tracklet.id,
            device_age=tracklet.age,
        )


# Type Aliases
type TrackletCallback[A: TrackerAnnotation | None] = Callable[[Tracklet[A]], None]
type TrackletDict[A: TrackerAnnotation | None] = dict[int, Tracklet[A]]
type TrackletDictCallback[A: TrackerAnnotation | None] = Callable[[TrackletDict[A]], None]
type TrackletListCallback[A: TrackerAnnotation | None] = Callable[[list[Tracklet[A]]], None]
