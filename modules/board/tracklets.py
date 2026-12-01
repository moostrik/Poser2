from __future__ import annotations

from threading import Lock
from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from modules.tracker import Tracklet, TrackerAnnotation


class HasTracklets[A: TrackerAnnotation | None](Protocol):
    """The host tracker's tracklets, by player slot, annotated as the tracker does (`A`)."""
    def get_tracklets(self) -> dict[int, Tracklet[A]]: ...
    def set_tracklets(self, tracklets: dict[int, Tracklet[A]]) -> None: ...


class TrackletStoreMixin[A: TrackerAnnotation | None]:
    """Thread-safe storage of the host tracker's tracklets."""

    def __init__(self) -> None:
        self._tracklet_lock = Lock()
        self._tracklets: dict[int, Tracklet[A]] = {}

    def get_tracklets(self) -> dict[int, Tracklet[A]]:
        with self._tracklet_lock:
            return self._tracklets

    def set_tracklets(self, tracklets: dict[int, Tracklet[A]]) -> None:
        with self._tracklet_lock:
            self._tracklets = tracklets
