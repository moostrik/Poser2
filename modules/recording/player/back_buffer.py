"""BackBuffer: the captures a play handed over last, each camera's, so a step back to one of their moments is served
from memory instead of a seek. A moment is camera 0's capture and every other camera's of the same play captured
within half a frame period of it, of every camera it has held since it was cleared. Its length is a count of camera 0's captures, from the seconds asked for and the fps,
and no more than a quarter of the memory free when the first capture comes, measured by that capture's real bytes."""

import logging
from collections import OrderedDict, deque
from dataclasses import replace
from threading import Lock

import numpy as np
import psutil

from ..capture import Capture

logger = logging.getLogger(__name__)

MEMORY_SHARE: float = 0.25      # of the memory free at the first capture, the most the buffer holds


def capture_bytes(capture: Capture) -> int:
    """The bytes a capture's pictures hold, each by the buffer it is a view of: a gray picture of an NV12 read holds the
    whole NV12 buffer."""
    held: dict[int, int] = {}
    for picture in capture.pictures.values():
        array: np.ndarray = picture.image
        base: object = array
        while isinstance(base, np.ndarray) and base.base is not None:
            base = base.base
        size: int = base.nbytes if isinstance(base, np.ndarray) else len(base) if isinstance(base, (bytes, bytearray, memoryview)) else array.nbytes
        held[id(base)] = size
    return sum(held.values())


class BackBuffer:
    def __init__(self, seconds: float, fps: float, num_cams: int) -> None:
        self.asked: int = max(1, round(seconds * fps))     # camera 0's captures asked for
        self.period: float = 1.0 / fps
        self.num_cams: int = num_cams
        self.length: int = 0                    # camera 0's captures held at most, set by the first capture
        self._lock: Lock = Lock()
        self._play: int = 0                     # the play the captures come from: times compare only within one
        self._moments: OrderedDict[tuple[int, int], tuple[int, Capture]] = OrderedDict()   # camera 0's, by (chunk, frame)
        self._others: dict[int, deque[tuple[int, Capture]]] = {}    # every other camera's, newest last

    def clear(self) -> None:
        """Holds nothing: a start, a stop, another recording."""
        with self._lock:
            self._moments.clear()
            self._others.clear()

    def new_play(self) -> None:
        """The captures from here are on a new clock: a jump. What is held stays."""
        with self._lock:
            self._play += 1

    def add(self, capture: Capture) -> None:
        """A capture handed over, on its reader's thread (`CaptureCallback`)."""
        with self._lock:
            if self.length == 0:
                self.length = self._size(capture)
            entry: tuple[int, Capture] = (self._play, capture)
            if capture.cam_id == 0:
                key: tuple[int, int] = (capture.source_frame.chunk, capture.source_frame.number)
                self._moments.pop(key, None)
                self._moments[key] = entry
                while len(self._moments) > self.length:
                    self._moments.popitem(last=False)
                return
            others: deque[tuple[int, Capture]] | None = self._others.get(capture.cam_id)
            if others is None:
                others = self._others[capture.cam_id] = deque(maxlen=self.length + 4)   # a camera runs a few ahead
            others.append(entry)

    def moment(self, chunk: int, frame: int, now: float) -> list[Capture] | None:
        """Every camera's capture of camera 0's frame `frame` of `chunk`, their times moved on together so camera 0's is
        `now`; None when any camera's is not held."""
        with self._lock:
            entry: tuple[int, Capture] | None = self._moments.get((chunk, frame))
            if entry is None:
                return None
            play, first = entry
            found: list[Capture] = [first]
            for cam_id in self._others:
                near: list[Capture] = [c for p, c in self._others.get(cam_id, ())
                                       if p == play and abs(c.timestamp - first.timestamp) < self.period / 2.0]
                if not near:
                    return None
                found.append(min(near, key=lambda c: abs(c.timestamp - first.timestamp)))
        shift: float = now - first.timestamp
        return [replace(capture, timestamp=capture.timestamp + shift) for capture in found]

    def _size(self, capture: Capture) -> int:
        """Camera 0's captures to hold: as asked, within the memory share, a moment being every camera's capture."""
        moment_bytes: int = max(1, capture_bytes(capture) * self.num_cams)
        fits: int = int(psutil.virtual_memory().available * MEMORY_SHARE // moment_bytes)
        length: int = max(1, min(self.asked, fits))
        if length < self.asked:
            logger.warning('Back buffer: %d frames of the %d asked fit a quarter of the free memory', length, self.asked)
        logger.info('Back buffer: %d frames, %.0f MB', length, length * moment_bytes / 1e6)
        return length
