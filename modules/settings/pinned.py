"""Pinned, the panel hint of a Field: that it is in the pinned bar."""

from enum import IntEnum


class Pinned(IntEnum):
    """The panel's pinned bar."""
    MAIN = 0        # the controls, the lights, the latencies and the app's own readouts
