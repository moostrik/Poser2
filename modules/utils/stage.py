"""Stage, a thread with an inbox: one stage of a pipeline (UTILS.md)."""

import logging
import time
from collections import deque
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from threading import Condition, Thread
from typing import Generic, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar('T')

WARN_INTERVAL: float = 1.0      # s: the shortest time between two warnings of a stage's drops


@dataclass
class _Entry(Generic[T]):
    item: T
    key: Hashable
    dropped: bool = False


class Stage(Generic[T]):
    """A stage's thread and inbox, held by the class that does the stage's job: the textbook SEDA stage.

    `submit` queues an item and returns. The inbox holds at most `size` items per key (`key(item)`, one key when
    `key` is None), or any number when `size` is None; a full key drops its oldest item. A dropped item keeps its
    place: the thread hands it to `missing` where it would have run, so what the stage hands on stays in the order
    the items came. The thread hands its job the items one by one (`job`), or all that wait as one batch (`batch`),
    the dropped ones of that batch to `missing` first, as each is older than the waiting ones of its key. The thread
    runs `setup` first (a model loaded on it); the items that come meanwhile wait, and a failing setup ends it. A failing
    item is logged and the next taken. The drops are counted (`dropped`, `on_dropped` with each new total) and warned
    of from the thread, at most once in `WARN_INTERVAL`, with the count since the last warning."""

    def __init__(self, name: str, *, job: Callable[[T], None] | None = None,
                 batch: Callable[[list[T]], None] | None = None, missing: Callable[[T], None] | None = None,
                 key: Callable[[T], Hashable] | None = None, size: int | None = 1,
                 on_dropped: Callable[[int], None] | None = None, setup: Callable[[], None] | None = None,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        if (job is None) == (batch is None):
            raise ValueError(f"Stage {name}: give one of job and batch")
        if size is not None and size < 1:
            raise ValueError(f"Stage {name}: size must be at least 1, or None")
        self.name: str = name
        self._job: Callable[[T], None] | None = job
        self._batch: Callable[[list[T]], None] | None = batch
        self._missing: Callable[[T], None] | None = missing
        self._key: Callable[[T], Hashable] | None = key
        self._size: int | None = size
        self._on_dropped: Callable[[int], None] | None = on_dropped
        self._setup: Callable[[], None] | None = setup
        self._clock: Callable[[], float] = clock
        self._wake: Condition = Condition()
        self._inbox: deque[_Entry[T]] = deque()
        self._waiting: dict[Hashable, int] = {}     # per key: the items waiting that are not dropped
        self._running: bool = False
        self._stopped: bool = False
        self._busy: bool = False                    # the thread is handing items on
        self._thread: Thread | None = None
        self.dropped: int = 0
        self._warned_at: float = float('-inf')
        self._unwarned: int = 0

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        with self._wake:
            if self._running:
                return
            self._running = True
            self._stopped = False
        self._thread = Thread(target=self._run, daemon=True, name=self.name)
        self._thread.start()

    def stop(self) -> None:
        """The thread ends; what still waits is let go and logged."""
        with self._wake:
            self._running = False
            self._stopped = True
            waiting: int = sum(1 for entry in self._inbox if not entry.dropped)
            self._inbox.clear()
            self._waiting.clear()
            self._wake.notify()
        if waiting:
            logger.info("%s: %d items let go at stop", self.name, waiting)
        thread: Thread | None = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None

    @property
    def running(self) -> bool:
        """Started and not stopped: what is submitted now is handed on."""
        with self._wake:
            return self._running

    def settle(self, timeout: float = 2.0) -> bool:
        """Waits until every item queued so far is handed on (or the stage stops); False when `timeout` (s) ran out."""
        with self._wake:
            return self._wake.wait_for(lambda: not self._running or (not self._inbox and not self._busy), timeout)

    @property
    def waiting(self) -> int:
        """The items in the inbox, the dropped ones that wait for `missing` included."""
        with self._wake:
            return len(self._inbox)

    # ── Input ──────────────────────────────────────────────────────────

    def submit(self, item: T, missing: bool = False) -> None:
        """The item queued for the thread; a full key drops its oldest. An item that comes `missing` (dropped before
        this stage) goes to `missing` in its place, neither counted nor taking room. Before `start` an error, after
        `stop` let go."""
        key: Hashable = self._key(item) if self._key is not None else None
        total: int | None = None
        with self._wake:
            if not self._running:
                if self._stopped:
                    return
                raise RuntimeError(f"{self.name}: an item before start")
            if missing:
                self._inbox.append(_Entry(item, key, dropped=True))
                self._wake.notify()
                return
            if self._size is not None and self._waiting.get(key, 0) >= self._size:
                for entry in self._inbox:
                    if entry.key == key and not entry.dropped:
                        entry.dropped = True
                        break
                self.dropped += 1
                self._unwarned += 1
                total = self.dropped
            else:
                self._waiting[key] = self._waiting.get(key, 0) + 1
            self._inbox.append(_Entry(item, key))
            self._wake.notify()
            if total is not None and self._on_dropped is not None:
                self._on_dropped(total)

    # ── The thread ─────────────────────────────────────────────────────

    def _run(self) -> None:
        if self._setup is not None:
            try:
                self._setup()
            except Exception:
                logger.exception("%s: its setup failed; the stage takes no items", self.name)
                return
        while True:
            with self._wake:
                while self._running and not self._inbox:
                    self._wake.wait()
                if not self._running:
                    return
                if self._batch is not None:
                    entries: list[_Entry[T]] = list(self._inbox)
                    self._inbox.clear()
                    self._waiting.clear()
                else:
                    entries = [self._inbox.popleft()]
                    if not entries[0].dropped:
                        self._waiting[entries[0].key] -= 1
                self._busy = True
            self._hand_on(entries)
            with self._wake:
                self._busy = False
                self._wake.notify_all()
            self._warn()

    def _hand_on(self, entries: list[_Entry[T]]) -> None:
        for entry in entries:
            if entry.dropped:
                self._call(self._missing, entry.item)
        kept: list[T] = [entry.item for entry in entries if not entry.dropped]
        if not kept:
            return
        if self._batch is not None:
            self._call(self._batch, kept)
        else:
            self._call(self._job, kept[0])

    def _call(self, function: Callable[..., None] | None, value: object) -> None:
        if function is None:
            return
        try:
            function(value)
        except Exception:
            logger.exception("%s: an item failed", self.name)

    def _warn(self) -> None:
        """The drops since the last warning, logged at most once in `WARN_INTERVAL`."""
        with self._wake:
            now: float = self._clock()
            if not self._unwarned or now - self._warned_at < WARN_INTERVAL:
                return
            unwarned: int = self._unwarned
            self._unwarned = 0
            self._warned_at = now
        logger.warning("%s: %d dropped", self.name, unwarned)
