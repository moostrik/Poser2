"""Latency: how long items take from their capture to a hand-on."""

import threading

from .performance_timer import PerformanceTimer
from .recent_values import RecentValues


class Latency:
    """The latencies of one hand-on over the last seconds, in ms: their average. Read at a
    given moment (`now`, perf_counter); NaN where no item came. Each latency is also a sample
    of the `PerformanceTimer` named `name`, so a timing session reports it."""

    def __init__(self, name: str) -> None:
        self.name: str = name
        self._latencies: RecentValues = RecentValues()
        self._lock: threading.Lock = threading.Lock()
        self._timer: PerformanceTimer = PerformanceTimer(name)

    def add(self, now: float, timestamp: float) -> float:
        """An item captured at `timestamp`, handed on at `now`; its latency (ms)."""
        latency: float = (now - timestamp) * 1000.0
        with self._lock:
            self._latencies.add(now, latency)
        self._timer.add_time(latency, report=False)
        return latency

    def get_average(self, now: float) -> float:
        with self._lock:
            _, latencies = self._latencies.recent(now)
            return float(latencies.mean()) if len(latencies) else float('nan')

    def reset(self) -> None:
        with self._lock:
            self._latencies.clear()
