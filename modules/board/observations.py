from __future__ import annotations

from threading import Lock
from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from modules.camera import Tracklet
    from modules.tracker import PanoramicAnnotation


class HasObservations(Protocol):
    """Every live per-camera observation from the panoramic tracker, one per camera that sees a player."""
    def get_observations(self) -> list[Tracklet[PanoramicAnnotation]]: ...
    def set_observations(self, observations: list[Tracklet[PanoramicAnnotation]]) -> None: ...


class ObservationStoreMixin:
    """Thread-safe storage for the tracker's per-camera observations."""

    def __init__(self) -> None:
        self._observation_lock = Lock()
        self._observations: list[Tracklet[PanoramicAnnotation]] = []

    def get_observations(self) -> list[Tracklet[PanoramicAnnotation]]:
        with self._observation_lock:
            return self._observations

    def set_observations(self, observations: list[Tracklet[PanoramicAnnotation]]) -> None:
        with self._observation_lock:
            self._observations = observations
