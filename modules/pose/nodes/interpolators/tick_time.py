"""What the interpolators that evaluate at a time share: the time a tick is for, and the horizon readout."""

HORIZON_PUBLISH: float = 1.0      # seconds between writes of the horizon readout


class TickGrid:
    """The time a tick is for when the step is FIXED: its place on a grid of output intervals, anchored at the
    first tick, counted per tick, and re-anchored when the clock drifts more than one interval from it."""

    def __init__(self) -> None:
        self._anchor: float | None = None
        self._index: int = 0

    def time(self, now: float, interval: float) -> float:
        """The grid's time for the tick at ``now``."""
        if self._anchor is None:
            self._anchor, self._index = now, 0
            return now
        self._index += 1
        grid = self._anchor + self._index * interval
        if abs(now - grid) > interval:
            self._anchor, self._index = now, 0     # the clock drifted a whole interval: re-anchor
            return now
        return grid

    def rescale(self, previous_interval: float) -> None:
        """The interval changed: the grid goes on from where it is, at the new one."""
        if self._anchor is not None:
            self._anchor += self._index * previous_interval
            self._index = 0

    def reset(self) -> None:
        self._anchor = None
        self._index = 0


class HorizonReadout:
    """The mean of the ticks' horizons over the last second, for a readout written about once a second."""

    def __init__(self) -> None:
        self._sum: float = 0.0
        self._count: int = 0
        self._published: float | None = None

    def record(self, horizon: float, now: float) -> float | None:
        """Add a tick's horizon (s); the mean in ms when a second has passed, else None."""
        self._sum += horizon
        self._count += 1
        if self._published is None:
            self._published = now
            return None
        if now - self._published < HORIZON_PUBLISH:
            return None
        mean = 1000.0 * self._sum / self._count
        self._sum, self._count, self._published = 0.0, 0, now
        return mean
