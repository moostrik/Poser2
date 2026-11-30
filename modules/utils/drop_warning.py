"""DropWarning: a drop count's warning. Drops are added on any thread; the owner's thread warns of them at most once in
`WARN_INTERVAL`, with the count since the last warning, so a burst of drops is one line. What is warned of goes into
one tally of the process, the drops of the last `TALLY_WINDOW` (`DropWarning.recent`)."""

import logging
from collections import deque
from threading import Lock
from typing import ClassVar

logger = logging.getLogger(__name__)

WARN_INTERVAL: float = 1.0      # s: the shortest time between two warnings of one count
TALLY_WINDOW: float = 10.0      # s: how long a warning's drops stay in the tally


class DropWarning:
    """See the module docstring. `name` begins the line: `<name>: <n> dropped`."""

    _tally: ClassVar[deque[tuple[float, int]]] = deque()        # (warned at, count), every DropWarning's
    _tally_lock: ClassVar[Lock] = Lock()

    def __init__(self, name: str) -> None:
        self.name: str = name
        self._lock: Lock = Lock()
        self._unwarned: int = 0
        self._warned_at: float = float('-inf')

    def add(self, count: int = 1) -> None:
        """Drops since the last warning."""
        if count <= 0:
            return
        with self._lock:
            self._unwarned += count

    def warn(self, now: float) -> None:
        """The drops since the last warning, logged when `WARN_INTERVAL` has passed since it; `now` in seconds, from
        the owner's clock."""
        with self._lock:
            if not self._unwarned or now - self._warned_at < WARN_INTERVAL:
                return
            unwarned: int = self._unwarned
            self._unwarned = 0
            self._warned_at = now
        with DropWarning._tally_lock:
            DropWarning._tally.append((now, unwarned))
        logger.warning("%s: %d dropped", self.name, unwarned)

    @classmethod
    def recent(cls, now: float) -> int:
        """The drops every count of the process warned of in the last `TALLY_WINDOW` up to `now` (perf_counter)."""
        with cls._tally_lock:
            while cls._tally and cls._tally[0][0] <= now - TALLY_WINDOW:
                cls._tally.popleft()
            return sum(count for _, count in cls._tally)
