# Standard library imports
from dataclasses import dataclass, field, replace
from typing import Callable, Protocol, cast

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
class Tracklet[A: TrackerAnnotation | None]:
    """A player as a host tracker knows them: what the camera reports (`CameraTracklet`), with the
    tracker's identity, timing and annotation `A`; its times are the messages' host times."""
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
type TrackletCallback[A: TrackerAnnotation | None] = Callable[[Tracklet[A]], None]
type TrackletDict[A: TrackerAnnotation | None] = dict[int, Tracklet[A]]
type TrackletDictCallback[A: TrackerAnnotation | None] = Callable[[TrackletDict[A]], None]
type TrackletListCallback[A: TrackerAnnotation | None] = Callable[[list[Tracklet[A]]], None]
