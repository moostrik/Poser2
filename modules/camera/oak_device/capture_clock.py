"""A depthai message's moment of capture and its latency on our clock, for the OAK backends (depthai 2 and 3 alike)."""

import logging
import time
from collections.abc import Callable
from datetime import timedelta
from typing import Protocol, cast

import depthai as dai

logger = logging.getLogger(__name__)

LATENCY_SMOOTHING: float = 0.1      # how hard each message pulls the latency reading

_future_capture_warned: bool = False     # a capture time after now is logged once per run
clock_now: Callable[[], timedelta] = cast(Callable[[], timedelta], dai.Clock.now)  # static; the stub says a method


class TimedMessage(Protocol):
    """A depthai message: its capture on depthai's clock."""
    def getTimestamp(self) -> timedelta: ...


def clock_offset() -> float:
    """`time.perf_counter()` less depthai's clock, in seconds: read once at a device's open, the one offset all its
    messages are stamped through."""
    return time.perf_counter() - clock_now().total_seconds()


def capture_time(message: TimedMessage, offset: float) -> float:
    """The message's moment of capture (the end of the exposure) on `time.perf_counter()`: its stamp on depthai's
    clock, which holds the device's capture time on the host's, through the device's `clock_offset`. Messages with
    one stamp get one capture time."""
    return message.getTimestamp().total_seconds() + offset


def smoothed_latency(previous: float, message: TimedMessage) -> float:
    """The latency reading in ms after this message, capture to arrival, on depthai's clock because the message's
    timestamp is. A reading for the panel; the frame's time is `capture_time`. A capture after now cannot be: it is
    warned of once a run, so the wrong time is fixed where it is made."""
    global _future_capture_warned
    latency: float = (clock_now() - message.getTimestamp()).total_seconds() * 1000.0
    if latency < 0.0 and not _future_capture_warned:
        _future_capture_warned = True
        logger.warning(f'a message was captured {-latency:.1f} ms after now by depthai\'s clock: its source stamps it '
                       f'wrong (logged once)')
    return latency if previous == 0.0 else previous + LATENCY_SMOOTHING * (latency - previous)
