"""FPS: a rate of events, from the gaps between their arrivals."""

import math
import threading

import numpy as np

from ..verdict import START_TIME, Verdict
from .recent_values import RecentValues, percentile

SMOOTH_SHARE: float = 0.75      # the share of its target a low is at least, between one refresh and two


class FPS:
    """A rate of events (frames, captures), in events per second, over the last `WINDOW` seconds: its average, and its
    lows, the 1% low the rate at the 99th percentile of the gaps, as RTSS and CapFrameX give it. They are read at a given moment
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

    def get_rate_low(self, now: float, share: float = 0.01) -> float:
        """The rate the longest `share` of the gaps is at or under: the 1% low, or another."""
        with self._lock:
            _, gaps = self._gaps.recent(now)
            if self._last is None or not len(gaps):
                return 0.0
            longest: float = percentile(np.append(gaps, max(0.0, now - self._last)), 1.0 - share)
            return 1.0 / longest if longest > 0.0 else 0.0

    def get_age(self, now: float) -> float:
        """The time since the last event (s); NaN before the first."""
        with self._lock:
            return math.nan if self._last is None else max(0.0, now - self._last)

    def reset(self) -> None:
        with self._lock:
            self._gaps.clear()
            self._last = None


def output_verdict(rate: FPS, now: float, started: float | None, target: float) -> tuple[Verdict, str]:
    """How smooth an output that started at `started` is at its target, and why: grey for `START_TIME` and without a
    target, amber when the 1% low is under `SMOOTH_SHARE` of it, red when the 5% low is; the reason names that low
    against the target, '' while green or grey."""
    if started is None or now - started < START_TIME or target <= 0.0:
        return Verdict.GREY, ''
    low_5: float = rate.get_rate_low(now, 0.05)
    if low_5 < SMOOTH_SHARE * target:
        return Verdict.RED, f'5% low {low_5:.0f} fps of {target:g}'
    low_1: float = rate.get_rate_low(now)
    if low_1 < SMOOTH_SHARE * target:
        return Verdict.AMBER, f'1% low {low_1:.0f} fps of {target:g}'
    return Verdict.GREEN, ''
