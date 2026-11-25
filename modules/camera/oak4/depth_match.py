"""DepthMatch: the OAK4's video frames matched back against the depth that went out, by capture time, to count the
frames whose depth never came. It holds no frame back, only counts.

Depth trails its video frame by about one frame **(seen: `inference_frame_join.py`, about 13 ms)**, so a video frame
counts once a later depth has gone out, or once `WAITING` newer video frames have come. The video and the depth
callbacks reach it on their own threads, under its lock."""

from collections import deque
from threading import Lock

from .. import CAPTURE_TOLERANCE

WAITING: int = 2        # newer video frames after which a frame's depth is taken as never coming


class DepthMatch:
    """See the module docstring."""

    def __init__(self) -> None:
        self._lock: Lock = Lock()
        self._waiting: deque[float] = deque()     # the capture times of the video frames still waiting for their depth
        self._dropped: int = 0

    @property
    def dropped(self) -> int:
        """Video frames whose depth never came, since the start."""
        with self._lock:
            return self._dropped

    def video(self, timestamp: float) -> int:
        """A video frame captured at `timestamp` went out; the count after it."""
        with self._lock:
            self._waiting.append(timestamp)
            while len(self._waiting) > WAITING:
                self._waiting.popleft()
                self._dropped += 1
            return self._dropped

    def depth(self, timestamp: float) -> int:
        """A depth captured at `timestamp` went out; the count after it."""
        with self._lock:
            while self._waiting and self._waiting[0] <= timestamp + CAPTURE_TOLERANCE:
                if self._waiting.popleft() < timestamp - CAPTURE_TOLERANCE:
                    self._dropped += 1      # older than this depth: its own never came
            return self._dropped

    def clear(self) -> None:
        """The camera closed: no frame waits any more; the count stays."""
        with self._lock:
            self._waiting.clear()
