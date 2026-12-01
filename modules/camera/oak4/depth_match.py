"""DepthMatch: the OAK4's depth paired with the video frame captured with it, by capture time, so the depth goes on
with that frame's stamp; the frames whose depth never came, and the depth whose frame never came, are counted. It
holds no frame back: a video frame counts once a later depth has gone out, or once `WAITING` newer video frames have
come. The video and the depth callbacks reach it on their own threads, under its lock."""

from collections import deque
from collections.abc import Callable
from threading import Lock

CAPTURE_TOLERANCE: float = 0.002   # s: a depth and its video frame carry device stamps this close (0.11 ms apart)
WAITING: int = 2        # newer video frames after which a frame's depth is taken as never coming


class DepthMatch:
    """The OAK4's depth paired by capture time with the video frame captured with it; `on_dropped` gets each increase
    of the count, under the lock."""

    def __init__(self, on_dropped: Callable[[int], None] | None = None) -> None:
        self._on_dropped: Callable[[int], None] | None = on_dropped
        self._lock: Lock = Lock()
        self._waiting: deque[float] = deque()     # the capture times of the video frames still waiting for their depth
        self._dropped: int = 0

    @property
    def dropped(self) -> int:
        """Video frames whose depth never came and depth whose video frame never came, since the start."""
        with self._lock:
            return self._dropped

    def video(self, timestamp: float) -> None:
        """A video frame captured at `timestamp` went out."""
        with self._lock:
            self._waiting.append(timestamp)
            while len(self._waiting) > WAITING:
                self._waiting.popleft()
                self._count_dropped()

    def depth(self, timestamp: float) -> float | None:
        """The capture time of the video frame a depth captured at `timestamp` goes on with; None, counted, when that
        frame never came."""
        with self._lock:
            while self._waiting and self._waiting[0] < timestamp - CAPTURE_TOLERANCE:
                self._waiting.popleft()
                self._count_dropped()       # older than this depth: its own never came
            if self._waiting and self._waiting[0] <= timestamp + CAPTURE_TOLERANCE:
                return self._waiting.popleft()
            self._count_dropped()
            return None

    def _count_dropped(self) -> None:
        self._dropped += 1
        if self._on_dropped is not None:
            self._on_dropped(1)

    def clear(self) -> None:
        """The camera closed: no frame waits any more; the count stays."""
        with self._lock:
            self._waiting.clear()
