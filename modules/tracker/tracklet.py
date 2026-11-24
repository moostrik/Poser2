# Standard library imports
from dataclasses import dataclass, field
from typing import Callable, Protocol, TypeAlias

import numpy as np

# Local application imports
from modules.camera import CameraTracklet, TrackingStatus
from modules.utils import Rect


class TrackerAnnotation(Protocol):
    """What a tracker says about a tracklet beyond its box: its world azimuth (degrees) and where
    it stands in the tracked zone (0 near edge, 1 far edge, NaN without a reading)."""
    @property
    def world_angle(self) -> float: ...

    @property
    def zone_distance(self) -> float: ...


@dataclass(frozen=True)
class Tracklet:
    """A person as a host tracker knows them: the world identity it decides on top of what the
    camera reports (`CameraTracklet`), with its own timing and annotation. Its times are on the
    one clock: `from_camera` takes the message's host time, and expiry is judged against the time
    of the tick that asks (`is_expired`), never a clock read."""
    cam_id: int
    track_id: int | None = field(default=None)   # the player slot; None while not on one
    world_id: int = field(default=-1)            # the identity in the panoramic store, never reused
    obs_id: int = field(default=-1)              # this observation's identity, assigned by a store

    timestamp: float = field(kw_only=True)     # the message this observation came with
    created_at: float = field(kw_only=True)
    last_active: float = field(kw_only=True)    # Last time person was actually detected (NEW/TRACKED)

    status: TrackingStatus = field(default=TrackingStatus.NEW)
    roi: Rect = field(default_factory=Rect)

    annotation: TrackerAnnotation | None = field(default=None)
    device_id: int = field(default=-1)
    device_age: int = field(default=0)
    keypoints: np.ndarray | None = field(default=None)   # the camera's, as `CameraTracklet.keypoints` has them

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
        """Get how long this person has been tracked"""
        return self.last_active - self.created_at

    def is_expired(self, now: float, threshold: float) -> bool:
        """True when the tracklet has not been updated within `threshold` seconds of `now`, the
        time of the frame or tick that asks."""
        return (now - self.last_active) > threshold

    @classmethod
    def from_camera(cls, tracklet: CameraTracklet) -> 'Tracklet':
        """The tracklet a camera reports, as the tracker takes it in."""
        return cls(
            cam_id=tracklet.cam_id,
            timestamp=tracklet.timestamp,
            created_at=tracklet.timestamp,
            last_active=tracklet.timestamp,
            status=tracklet.status,
            roi=tracklet.roi,
            device_id=tracklet.id,
            device_age=tracklet.age,
            keypoints=tracklet.keypoints,
        )



# Type Aliases
TrackletCallback: TypeAlias = Callable[[Tracklet], None]
TrackletDict: TypeAlias = dict[int, Tracklet]
TrackletDictCallback: TypeAlias = Callable[[TrackletDict], None]
TrackletListCallback: TypeAlias = Callable[[list[Tracklet]], None]
