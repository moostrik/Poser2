"""Latency: how long items take from their capture to a hand-on."""

import threading

from .recent_values import RecentValues, percentile_99


class Latency:
    """The latencies of one hand-on over the last seconds, in ms: their average and their 99th percentile. Read at a
    given moment (`now`, perf_counter); 0 where no item came."""

    def __init__(self) -> None:
        self._latencies: RecentValues = RecentValues()
        self._lock: threading.Lock = threading.Lock()

    def add(self, now: float, timestamp: float) -> float:
        """An item captured at `timestamp`, handed on at `now`; its latency (ms)."""
        latency: float = (now - timestamp) * 1000.0
        with self._lock:
            self._latencies.add(now, latency)
        return latency

    def get_average(self, now: float) -> float:
        with self._lock:
            _, latencies = self._latencies.recent(now)
            return float(latencies.mean()) if len(latencies) else 0.0

    def get_percentile_99(self, now: float) -> float:
        with self._lock:
            _, latencies = self._latencies.recent(now)
            return percentile_99(latencies) if len(latencies) else 0.0

    def reset(self) -> None:
        with self._lock:
            self._latencies.clear()
