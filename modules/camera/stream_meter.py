"""StreamMeter: one stream measured against a requested rate, a camera's or a model's, its rate, latency and verdict
into its group; and the readout of one stream of several cameras, the worst camera's, into the group they share."""

from collections.abc import Sequence

from modules.utils import FPS, Latency, PerformanceTimer, Verdict

from .settings import StreamSettings

# The fraction a stream's measured rate may drift from the requested rate before it is off.
FPS_TOLERANCE: float = 0.05


class StreamMeter:
    """The rate and latency records of one stream, its part's writer. What makes the stream adds each item where it
    is made, on the thread it comes on; `update`, on the app's tick, writes the rate, the latency and the verdict into
    the stream's group, so a stream that stopped falls to 0 there and its latency is NaN. `name` is the part's, as the
    camera's status names it. Its latencies and the intervals between its items' stamps are also samples of the
    timers `<name> latency` and `<name> interval`, so a timing session reports them."""

    def __init__(self, settings: StreamSettings, name: str) -> None:
        self.settings: StreamSettings = settings
        self.name: str = name
        self._rate: FPS = FPS()
        self._latency: Latency = Latency(f'{name} latency')
        self._interval: PerformanceTimer = PerformanceTimer(f'{name} interval')
        self._stamp: float | None = None    # the last item's stamp (perf_counter), its arrival without one
        self.fps: float = 0.0               # the rate at the last update (/s)
        self.health: Verdict = Verdict.GREY
        self.reason: str = ''               # why it is off, as the log names it; '' when it is not

    def add(self, arrival: float, timestamp: float | None = None) -> float | None:
        """An item that arrived at `arrival` (perf_counter), captured at `timestamp`; None for a stream stamped at its
        arrival, which has no latency. Its latency (ms), None without a capture time."""
        self._rate.processed(arrival)
        stamp: float = arrival if timestamp is None else timestamp
        if self._stamp is not None:
            self._interval.add_time((stamp - self._stamp) * 1000.0, report=False)
        self._stamp = stamp
        return None if timestamp is None else self._latency.add(arrival, timestamp)

    def update(self, now: float, requested_fps: float | None = None) -> None:
        """The rate and latency at `now` (perf_counter), and the verdict on the rate against `requested_fps`: green
        within `FPS_TOLERANCE` of it, amber off it, gray without one."""
        self.fps = round(self._rate.get_rate_average(now), 1)
        if requested_fps is None or requested_fps <= 0.0:
            self.health, self.reason = Verdict.GREY, ''
        elif abs(self.fps / requested_fps - 1.0) > FPS_TOLERANCE:
            self.health, self.reason = Verdict.AMBER, f'{self.name} {self.fps:.1f} fps of {requested_fps:g}'
        else:
            self.health, self.reason = Verdict.GREEN, ''
        settings: StreamSettings = self.settings
        settings.fps = self.fps
        settings.latency = round(self._latency.get_average(now), 1)
        settings.reason = self.reason
        settings.health = self.health

    def reset(self) -> None:
        """The camera closed: the records start again, the rate is 0 and the latency NaN."""
        self._rate.reset()
        self._latency.reset()
        self._stamp = None
        self.update(0.0)


def update_readout(meters: Sequence[StreamMeter], now: float, requested_fps: float | Sequence[float]) -> None:
    """The cameras' meters of one stream at `now`, against `requested_fps`, one rate for all or one a meter; the worst
    camera's, by verdict then rate, shown, written last into the group they share. Without meters the group keeps its
    gray."""
    if not meters:
        return
    rates: list[float] = list(requested_fps) if isinstance(requested_fps, Sequence) else [requested_fps] * len(meters)
    for meter, rate in zip(meters, rates):
        meter.update(now, rate)
    worst: int = max(range(len(meters)), key=lambda i: (meters[i].health, -meters[i].fps))
    if len(meters) > 1:
        meters[worst].update(now, rates[worst])
