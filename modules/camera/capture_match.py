"""Matching the items of one capture by capture time: an item's values of one camera kept by time (`CaptureStream`);
when a capture goes out is each join's own."""

from collections import deque
from typing import Iterator

from .frame import CAPTURE_TOLERANCE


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
