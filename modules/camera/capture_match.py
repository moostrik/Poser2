"""Matching the items of one capture by capture time: an item's values of one camera kept by time (`CaptureStream`),
and a count of items per camera, warned of from its owner's thread (`MissedItems`); when a capture goes out is each
join's own."""

import logging
import time
from collections import deque
from threading import Lock
from typing import Iterator

from .frame import CAPTURE_TOLERANCE

logger = logging.getLogger(__name__)

WARN_INTERVAL: float = 1.0      # s: the shortest time between two warnings of one count


class CaptureStream[T]:
    """One item of one camera: the newest `kept` values with their capture times, oldest first. Not locked: the
    join that owns it holds its own lock around it."""

    def __init__(self, kept: int) -> None:
        self._values: deque[tuple[float, T]] = deque(maxlen=kept)

    def __iter__(self) -> Iterator[tuple[float, T]]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def add(self, timestamp: float, value: T) -> tuple[float, T] | None:
        """Keep `value`; the oldest, with its capture time, when it went to make room, a value no capture took."""
        pushed: tuple[float, T] | None = self._values[0] if len(self._values) == self._values.maxlen else None
        self._values.append((timestamp, value))
        return pushed

    def at(self, timestamp: float) -> T | None:
        """The value captured at `timestamp`; None when it has not come in."""
        for value_time, value in self._values:
            if abs(value_time - timestamp) <= CAPTURE_TOLERANCE:
                return value
        return None

    def before(self, timestamp: float) -> T | None:
        """The newest value captured before `timestamp`; None when there is none."""
        for value_time, value in reversed(self._values):
            if value_time < timestamp:
                return value
        return None

    def newest(self) -> float | None:
        """The capture time of the newest value; None while there is none."""
        return self._values[-1][0] if self._values else None

    def keeps_up(self, last: float) -> bool:
        """The newest is as new as `last`, the camera's last capture: the next one is on its way. False while
        there is none, and while the stream runs a frame or more behind."""
        newest: float | None = self.newest()
        return newest is not None and newest >= last - CAPTURE_TOLERANCE

    def take_through(self, timestamp: float) -> list[tuple[float, T]]:
        """Remove what was captured up to `timestamp`; those captured before it, which no capture will take any more,
        oldest first."""
        before: list[tuple[float, T]] = []
        while self._values and self._values[0][0] <= timestamp + CAPTURE_TOLERANCE:
            value_time, value = self._values.popleft()
            if value_time < timestamp - CAPTURE_TOLERANCE:
                before.append((value_time, value))
        return before

    def clear(self) -> None:
        self._values.clear()


class MissedItems:
    """A count of items per camera and kind; `warn` logs the rise at most once in `WARN_INTERVAL`."""

    def __init__(self, name: str) -> None:
        self.name: str = name
        self._lock: Lock = Lock()
        self._counts: dict[tuple[int, str], int] = {}
        self._warned: float = float('-inf')
        self._unwarned: dict[tuple[int, str], int] = {}

    def count(self, cam_id: int, kind: str, missed: int = 1) -> None:
        if missed <= 0:
            return
        with self._lock:
            key: tuple[int, str] = (cam_id, kind)
            self._counts[key] = self._counts.get(key, 0) + missed
            self._unwarned[key] = self._unwarned.get(key, 0) + missed

    def warn(self) -> None:
        """Log what was counted since the last warning, at most once in `WARN_INTERVAL`: called by the owner's own
        thread, never where the count is made."""
        with self._lock:
            now: float = time.perf_counter()
            if not self._unwarned or now - self._warned < WARN_INTERVAL:
                return
            self._warned = now
            unwarned: dict[tuple[int, str], int] = self._unwarned
            self._unwarned = {}
        logger.warning('%s: %s', self.name, ', '.join(f'cam {cam} {kind} missed {n}' for (cam, kind), n in sorted(unwarned.items())))

    def total(self, kind: str) -> int:
        """Missed of `kind` over every camera."""
        with self._lock:
            return sum(n for (_, name), n in self._counts.items() if name == kind)
