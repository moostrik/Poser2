"""A recorded capture as the player hands it over (`Capture`), and the recorded frame a capture is (`SourceFrame`)."""

from dataclasses import dataclass
from typing import Callable, TypeAlias

import numpy as np

from .track import LineSample, TrackHeader


@dataclass(frozen=True)
class SourceFrame:
    """The recorded frame a capture is: its chunk and its number in it."""
    chunk: int
    number: int


@dataclass(frozen=True)
class Capture:
    """One camera's recorded capture as the player hands it over: its capture on the play's clock (its hand-over for a
    clip without recorded times), the recorded frame it is, its pictures by track name (one that never came is absent)
    and each one's recorded latency (None where none was recorded), the samples of the line tracks
    the app plays at its time, by track name (a sample that never came is absent), and its chunk's headers by name."""
    cam_id: int
    timestamp: float
    source_frame: SourceFrame
    pictures: dict[str, np.ndarray]
    latencies: dict[str, float | None]
    lines: dict[str, LineSample]
    headers: dict[str, TrackHeader]


CaptureCallback: TypeAlias = Callable[[Capture], None]
