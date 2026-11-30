"""RecentValues: the values of the last seconds, the window of `FPS` and `Latency`."""

import numpy as np

WINDOW: float = 10.0    # s the values are kept: 600 frames at 60 fps


class RecentValues:
    """Values with the moment each was added, those of the last `window` seconds. Not locked: the record that holds
    it locks."""

    def __init__(self, window: float = WINDOW) -> None:
        self.window: float = window
        # Both contiguous, so a reading takes a slice: the values kept are [start, end)
        self._times: np.ndarray = np.zeros(1024, np.float64)
        self._values: np.ndarray = np.zeros(1024, np.float64)
        self._start: int = 0
        self._end: int = 0

    def add(self, now: float, value: float) -> None:
        self._trim(now)
        if self._end == len(self._times):
            self._make_room()
        self._times[self._end] = now
        self._values[self._end] = value
        self._end += 1

    def recent(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        """Views of the moments and values of the last `window` seconds, oldest first."""
        self._trim(now)
        return self._times[self._start:self._end], self._values[self._start:self._end]

    def clear(self) -> None:
        self._start = self._end = 0

    def _trim(self, now: float) -> None:
        kept: np.ndarray = self._times[self._start:self._end]
        self._start += int(np.searchsorted(kept, now - self.window, side='right'))

    def _make_room(self) -> None:
        """The values kept moved to the front, the arrays doubled when they fill more than half of them."""
        count: int = self._end - self._start
        size: int = len(self._times) * (2 if count > len(self._times) // 2 else 1)
        for name in ('_times', '_values'):
            old: np.ndarray = getattr(self, name)
            new: np.ndarray = np.zeros(size, np.float64)
            new[:count] = old[self._start:self._end]
            setattr(self, name, new)
        self._start, self._end = 0, count


def percentile_99(values: np.ndarray) -> float:
    """The 99th percentile of values that are there: the smallest one at or above 99% of them (the nearest rank)."""
    rank: int = int(np.ceil(0.99 * len(values))) - 1
    return float(np.partition(values, rank)[rank])
