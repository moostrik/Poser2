"""TrackReplay: the replay of one producer's tracks of one camera, pictures and lines alike, from the player's
captures: each item decoded through the producer's `TrackCodec` and handed out at its recorded latency after its
capture, no sooner than the item before it, as it came live. An item's tracks are the codec's (`item_tracks`); its
latency is that of the first of them that holds one, a picture's from its capture's line, a line's from its sample.
An item with none recorded plays at its capture, held only by that order. Its callbacks are called from its own
thread, which waits on a `utils.Waker`; a jump of the player drops what still waits.

A replay stands in for its producer and judges what it hands on as the producer would live: while its camera's
captures since the last jump have held none of its items, it sets its fault on the player ("camera 0 poses: none"),
cleared by the first item or the next jump. A track the recording lacks is judged here, by the part that uses it."""

import heapq
import logging
import math
import time
from threading import Lock, Thread
from typing import Any, Callable, Protocol

from modules.utils import Broadcast, Waker

from ..capture import Capture, CaptureCallback
from ..track import LineSample, TrackCodec

logger = logging.getLogger(__name__)


class ReplayFeed(Protocol):
    """What a replay needs of a player: its captures and its jumps, and its light to set a fault on (`Player`)."""
    def add_capture_callback(self, callback: CaptureCallback) -> None: ...
    def add_jump_callback(self, callback: Callable[[], None]) -> None: ...
    def set_fault(self, name: str, reason: str) -> None: ...


def item_latency(capture: Capture, tracks: tuple[str, ...]) -> tuple[bool, float | None]:
    """Whether any of an item's tracks came with the capture, and the latency of the first that holds one."""
    came: bool = False
    for track in tracks:
        sample: LineSample | None = capture.lines.get(track)
        if track in capture.pictures:
            came = True
            latency: float | None = capture.latencies.get(track)
        elif sample is not None:
            came = True
            latency = sample.latency
        else:
            continue
        if latency is not None:
            return True, latency
    return came, None


def item_capture(capture: Capture, tracks: tuple[str, ...]) -> Capture:
    """The part of a capture that one item's tracks hold."""
    return Capture(capture.cam_id, capture.timestamp, capture.source_frame,
                   {name: picture for name, picture in capture.pictures.items() if name in tracks},
                   {name: latency for name, latency in capture.latencies.items() if name in tracks},
                   {name: sample for name, sample in capture.lines.items() if name in tracks}, capture.headers)


class TrackReplay:
    def __init__(self, player: ReplayFeed, codec: TrackCodec, cam_id: int, name: str) -> None:
        """`name`: the producer's, for its thread and its log."""
        self.player: ReplayFeed = player
        self.codec: TrackCodec = codec
        self.cam_id: int = cam_id
        self.name: str = name
        self.running: bool = False

        self._waiting: list[tuple[float, int, Any]] = []    # (due, order, item), under the lock
        self._order: int = 0
        self._last_due: float = -math.inf                   # the newest item's moment, until a jump
        self._found: bool = False                           # an item came since the last jump
        self._faulted: bool = False                         # its fault is set on the player
        self._lock: Lock = Lock()
        self._waker: Waker = Waker()
        self._thread: Thread | None = None
        self._callbacks: Broadcast[[Any]] = Broadcast(name=f'{name} replay')

    def add_callback(self, callback: Callable[[Any], None]) -> None:
        """Each decoded item at its moment, on this replay's thread."""
        self._callbacks.add_callback(callback)

    def start(self) -> None:
        """Hooks into the player (before it runs), and starts the thread the items go out on."""
        self.player.add_capture_callback(self._capture_callback)
        self.player.add_jump_callback(self._on_jump)
        self.running = True
        self._thread = Thread(target=self._send, daemon=True, name=f'{self.name}Replay{self.cam_id}')
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self.running = False
            self._waiting.clear()
        self._waker.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                return
        self._waker.close()

    def _capture_callback(self, capture: Capture) -> None:
        """A capture, on the player's thread: each item of it decoded, due its latency after the capture, no sooner
        than the item before it."""
        if not self.running or capture.cam_id != self.cam_id:
            return
        decoded: list[tuple[float, Any]] = []
        for tracks in self.codec.item_tracks:
            came, latency = item_latency(capture, tracks)
            if not came:
                continue
            due: float = capture.timestamp + (latency if latency is not None else 0.0)
            decoded += [(due, item) for item in self.codec.decode(item_capture(capture, tracks))]
        if not decoded:
            self._judge(False)
            return
        self._judge(True)
        with self._lock:
            if not self.running:
                return
            for due, item in decoded:
                self._last_due = max(due, self._last_due)
                heapq.heappush(self._waiting, (self._last_due, self._order, item))
                self._order += 1
        self._waker.set()

    def _on_jump(self) -> None:
        """The player starts somewhere that does not follow what played (a seek, another folder): what still waits
        belongs to the captures before it, and is dropped."""
        with self._lock:
            self._waiting.clear()
            self._last_due = -math.inf
            self._found = False
            faulted: bool = self._faulted
            self._faulted = False
        if faulted:
            self.player.set_fault(self._fault_name, '')

    @property
    def _fault_name(self) -> str:
        return f'{self.name} replay {self.cam_id}'

    def _judge(self, found: bool) -> None:
        """A capture of its camera held an item (`found`) or none: the fault set while none came since the last jump,
        cleared by the first that does."""
        with self._lock:
            if found:
                self._found = True
            change: bool = self._faulted != (not self._found)
            self._faulted = not self._found
        if not change:
            return
        if self._faulted:
            reason: str = f'camera {self.cam_id} {self.name.lower()}: none'
            logger.warning('%s', reason)
            self.player.set_fault(self._fault_name, reason)
        else:
            self.player.set_fault(self._fault_name, '')

    def _send(self) -> None:
        """This replay's thread: each waiting item out at its moment."""
        while True:
            with self._lock:
                if not self.running:
                    return
                due: float | None = self._waiting[0][0] if self._waiting else None
                item: Any = None
                ready: bool = due is not None and due <= time.perf_counter()
                if ready:
                    _, _, item = heapq.heappop(self._waiting)
            if not ready:
                self._waker.wait(due)
                continue
            self._callbacks(item)
