"""DropWarning: a drop count's warning. Drops are added on any thread, and go into one tally of the process at once:
per stage, the drops of the last `TALLY_WINDOW` and since the start of the run (`DropWarning.counts`). The owner's
thread warns of them at most once in `WARN_INTERVAL`, with the count since the last warning, so a burst of drops is
one line."""

import logging
import time
from collections import deque
from collections.abc import Callable
from threading import Lock
from typing import ClassVar, NamedTuple

from .verdict import Verdict

logger = logging.getLogger(__name__)

WARN_INTERVAL: float = 1.0      # s: the shortest time between two warnings of one count
TALLY_WINDOW: float = 10.0      # s: how long a drop counts as recent in the tally
START_TIME: float = 10.0        # s: from the first picture, the drops are not judged yet


class DropCount(NamedTuple):
    """A stage's drops in the tally: those of the last `TALLY_WINDOW`, and those since the start of the run."""
    recent: int
    total: int


class DropWarning:
    """See the module docstring. `stage` is the stage the drops are counted under; it and `reason`, when there is one,
    begin the line: `<stage> <reason>: <n> dropped`. `clock` stamps a drop in the tally."""

    _recent: ClassVar[deque[tuple[float, str, int]]] = deque()      # (dropped at, stage, count), every DropWarning's, the last `TALLY_WINDOW`
    _totals: ClassVar[dict[str, int]] = {}                          # per stage that dropped, since the start of the run
    _first_picture: ClassVar[float | None] = None                   # when the app first showed one (perf_counter)
    _tally_lock: ClassVar[Lock] = Lock()

    def __init__(self, stage: str, reason: str = '', clock: Callable[[], float] = time.perf_counter) -> None:
        self.stage: str = stage
        self.reason: str = reason
        self._clock: Callable[[], float] = clock
        self._lock: Lock = Lock()
        self._total: int = 0
        self._unwarned: int = 0
        self._warned_at: float = float('-inf')

    @property
    def total(self) -> int:
        """This warning's drops since its start."""
        with self._lock:
            return self._total

    def add(self, count: int = 1) -> None:
        """Drops that happened now: into the tally, and to warn of next."""
        if count <= 0:
            return
        with self._lock:
            self._total += count
            self._unwarned += count
        with DropWarning._tally_lock:
            now: float = self._clock()
            DropWarning._forget(now)
            DropWarning._recent.append((now, self.stage, count))
            DropWarning._totals[self.stage] = DropWarning._totals.get(self.stage, 0) + count

    def warn(self, now: float) -> None:
        """The drops since the last warning, logged when `WARN_INTERVAL` has passed since it; `now` in seconds, from
        the owner's clock."""
        with self._lock:
            if not self._unwarned or now - self._warned_at < WARN_INTERVAL:
                return
            unwarned: int = self._unwarned
            self._unwarned = 0
            self._warned_at = now
        logger.warning("%s: %d dropped", f'{self.stage} {self.reason}'.strip(), unwarned)

    # ── The tally ──────────────────────────────────────────────────────

    @classmethod
    def counts(cls, now: float) -> dict[str, DropCount]:
        """Per stage that dropped, its drops of the last `TALLY_WINDOW` up to `now` (perf_counter) and since the start
        of the run."""
        with cls._tally_lock:
            cls._forget(now)
            recent: dict[str, int] = {}
            for _, stage, count in cls._recent:
                recent[stage] = recent.get(stage, 0) + count
            return {stage: DropCount(recent.get(stage, 0), total) for stage, total in cls._totals.items()}

    @classmethod
    def recent(cls, now: float) -> int:
        """The drops of every stage in the last `TALLY_WINDOW` up to `now` (perf_counter)."""
        return sum(count.recent for count in cls.counts(now).values())

    @classmethod
    def set_first_picture(cls, now: float) -> None:
        """The app shows its first picture, at `now` (perf_counter): the drops are judged from `START_TIME` on; a later
        call changes nothing."""
        with cls._tally_lock:
            if cls._first_picture is None:
                cls._first_picture = now

    @classmethod
    def verdict(cls, now: float) -> Verdict:
        """What the drops of the last `TALLY_WINDOW` up to `now` (perf_counter) say: grey until `START_TIME` after the
        first picture, green without any, red with one in each of its seconds, else amber."""
        with cls._tally_lock:
            if cls._first_picture is None or now - cls._first_picture < START_TIME:
                return Verdict.GREY
            cls._forget(now)
            seconds: set[int] = {int(now - dropped_at) for dropped_at, _, _ in cls._recent}
        if not seconds:
            return Verdict.GREEN
        return Verdict.RED if len(seconds) >= TALLY_WINDOW else Verdict.AMBER

    @classmethod
    def clear(cls) -> None:
        """Empties the tally, for a test."""
        with cls._tally_lock:
            cls._first_picture = None
            cls._recent.clear()
            cls._totals.clear()

    @classmethod
    def _forget(cls, now: float) -> None:
        while cls._recent and cls._recent[0][0] <= now - TALLY_WINDOW:
            cls._recent.popleft()
