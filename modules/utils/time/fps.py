"""FPS: a rate of events, from the gaps between their arrivals."""

import math
import threading

import numpy as np

from .recent_values import RecentValues, percentile_99

RATE_TOLERANCE: float = 0.05    # the share of its target an average rate may differ from it
LOW_SHARE: float = 0.9          # the share of its target a 1% low is at least


class FPS:
    """A rate of events (frames, captures), in events per second, over the last `WINDOW` seconds: its average, and its
    1% low, the rate at the 99th percentile of the gaps, as RTSS and CapFrameX give it. Both are read at a given moment
    (`now`, perf_counter) and count the gap still open then, so a stream that stopped falls to 0."""

    def __init__(self) -> None:
        self._gaps: RecentValues = RecentValues()       # each gap at the moment it ended
        self._last: float | None = None
        self._lock: threading.Lock = threading.Lock()

    def processed(self, now: float) -> None:
        """An event, at `now`."""
        with self._lock:
            if self._last is not None:
                self._gaps.add(now, now - self._last)
            self._last = now

    def get_rate_average(self, now: float) -> float:
        """The gaps in the window over the time they span; of the first, the part in the window."""
        with self._lock:
            times, gaps = self._gaps.recent(now)
            if self._last is None or not len(gaps):
                return 0.0
            start: float = max(float(times[0] - gaps[0]), now - self._gaps.window)
            span: float = max(now, self._last) - start
            first: float = float((times[0] - start) / gaps[0]) if gaps[0] > 0.0 else 1.0
            return (len(gaps) - 1 + first) / span if span > 0.0 else 0.0

    def get_rate_low(self, now: float) -> float:
        """The rate at the 99th percentile of the gaps."""
        with self._lock:
            _, gaps = self._gaps.recent(now)
            if self._last is None or not len(gaps):
                return 0.0
            longest: float = percentile_99(np.append(gaps, max(0.0, now - self._last)))
            return 1.0 / longest if longest > 0.0 else 0.0

    def get_age(self, now: float) -> float:
        """The time since the last event (s); NaN before the first."""
        with self._lock:
            return math.nan if self._last is None else max(0.0, now - self._last)

    def reset(self) -> None:
        with self._lock:
            self._gaps.clear()
            self._last = None


def on_target(average: float, low: float, target: float) -> bool:
    """Whether a rate keeps its target: its average within `RATE_TOLERANCE` of it, its 1% low at least `LOW_SHARE`
    of it."""
    return abs(average - target) <= RATE_TOLERANCE * target and low >= LOW_SHARE * target
