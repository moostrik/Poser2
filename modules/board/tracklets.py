from __future__ import annotations

from threading import Lock
from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from modules.tracker import PanoramicAnnotation, Tracklet


class HasTracklets(Protocol):
    """Panoramic tracker tracklet access."""
    def get_tracklets(self) -> dict[int, Tracklet[PanoramicAnnotation]]: ...
    def set_tracklets(self, tracklets: dict[int, Tracklet[PanoramicAnnotation]]) -> None: ...


class TrackletStoreMixin:
    """Thread-safe panoramic tracklet storage."""

    def __init__(self) -> None:
        self._tracklet_lock = Lock()
        self._tracklets: dict[int, Tracklet[PanoramicAnnotation]] = {}

    def get_tracklets(self) -> dict[int, Tracklet[PanoramicAnnotation]]:
        with self._tracklet_lock:
            return self._tracklets

    def set_tracklets(self, tracklets: dict[int, Tracklet[PanoramicAnnotation]]) -> None:
        with self._tracklet_lock:
            self._tracklets = tracklets
