"""DropWarning: a drop count's warning. Drops are added on any thread; the owner's thread warns of them at most once in
`WARN_INTERVAL`, with the count since the last warning, so a burst of drops is one line."""

import logging
from threading import Lock

logger = logging.getLogger(__name__)

WARN_INTERVAL: float = 1.0      # s: the shortest time between two warnings of one count


class DropWarning:
    """See the module docstring. `name` begins the line: `<name>: <n> dropped`."""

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
        logger.warning("%s: %d dropped", self.name, unwarned)
