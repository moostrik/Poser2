"""Verdict: what a light of the panel says of one thing."""

from enum import IntEnum, auto

START_TIME: float = 10.0        # s: how long a light is grey from the start of what it judges


class Verdict(IntEnum):
    """Grey, it cannot judge yet; green; amber, something is off and the installation goes on; red, it does not."""
    GREY = 0
    GREEN = auto()
    AMBER = auto()
    RED = auto()
