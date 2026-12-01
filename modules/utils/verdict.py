"""Verdict: what a light of the panel says of one thing."""

from enum import IntEnum, auto


class Verdict(IntEnum):
    """Grey, it cannot judge yet; green; amber, something is off and the show goes on; red, it does not."""
    GREY = 0
    GREEN = auto()
    AMBER = auto()
    RED = auto()
