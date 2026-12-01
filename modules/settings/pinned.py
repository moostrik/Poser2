"""Pinned, the panel hint of a Field: which of the pinned bar's rows it is in."""

from enum import IntEnum


class Pinned(IntEnum):
    """A row of the panel's pinned bar."""
    MAIN = 0        # the controls and the readouts of how the app runs
    LATENCY = 1     # the steps' latencies, folded away
    DROPS = 2       # the stages' drops, folded away
