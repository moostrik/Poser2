"""The join of the two-model chain's tracklets and its crop lists per frame, which name the players' slots."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Lock

from .. import CameraCrop, CameraTracklet

Joined = tuple[float, list[CameraTracklet]]  # a frame's capture time and its tracklets, each with its slot


@dataclass
class _Halves:
    """One frame's two streams as they come in: its tracklets, and its players' slots by device id; None until that
    stream's message is in. `timestamp` is the frame's capture time, from either."""
    timestamp: float
    tracklets: list[CameraTracklet] | None = None
    slots: dict[int, int] | None = None


class SlotJoin:
    """Puts each frame's slots on its tracklets, by the frame's sequence number and the player's device id, and hands the
    frames on in capture order: a frame waits for both halves, and the newer ones wait behind it. Each stream is in
    capture order, so a half still missing once its stream brought a newer frame's never comes, nor does one older
    than `keep` newer frames: the frame goes out with what it has, its tracklets without slots counted once in
    `dropped`; a frame whose tracklets never came lost them upstream, goes out with nothing and is not counted. A half
    that comes after its frame went out is turned away. The two halves come on two threads; the frames and the count
    are kept under a lock, and `on_dropped` gets each increase of the count under it."""

    def __init__(self, keep: int = 8, on_dropped: Callable[[int], None] | None = None) -> None:
        self.keep: int = keep
        self.on_dropped: Callable[[int], None] | None = on_dropped
        self._lock: Lock = Lock()
        self.frames: dict[int, _Halves] = {}
        self.dropped: int = 0
        self.joined: int = 0
        self._newest_out: int = -1          # the newest frame number gone out; a half at or below it comes too late
        self._newest_tracklets: int = -1    # the newest frame number of each stream
        self._newest_crops: int = -1

    def put_tracklets(self, seq: int, timestamp: float, tracklets: list[CameraTracklet]) -> list[Joined]:
        """The tracklets of frame `seq`, captured at `timestamp`; the frames that go out after it, in order."""
        with self._lock:
            halves: _Halves | None = self._frame(seq, timestamp)
            if halves is None:
                return []
            halves.tracklets = tracklets
            self._newest_tracklets = max(self._newest_tracklets, seq)
            return self._release()

    def put_crops(self, seq: int, timestamp: float, crops: list[CameraCrop]) -> list[Joined]:
        """The crop list of frame `seq`, captured at `timestamp`, cut or not; the frames that go out after it, in
        order."""
        with self._lock:
            halves: _Halves | None = self._frame(seq, timestamp)
            if halves is None:
                return []
            halves.slots = {crop.device_id: crop.track_id for crop in crops}
            self._newest_crops = max(self._newest_crops, seq)
            return self._release()

    def clear(self) -> None:
        """Empties the join for a new pipeline, whose frame numbers may start again: each frame left with its tracklets
        counts as dropped, and no number is too late any more."""
        with self._lock:
            left: int = sum(1 for halves in self.frames.values() if halves.tracklets is not None)
            self.frames.clear()
            self._newest_out = self._newest_tracklets = self._newest_crops = -1
            if left:
                self._count_dropped(left)

    def _frame(self, seq: int, timestamp: float) -> _Halves | None:
        """Frame `seq`'s halves; None when the frame went out already."""
        if seq <= self._newest_out:
            return None
        if seq not in self.frames:
            self.frames[seq] = _Halves(timestamp)
        return self.frames[seq]

    def _count_dropped(self, count: int) -> None:
        self.dropped += count
        if self.on_dropped is not None:
            self.on_dropped(count)

    def _release(self) -> list[Joined]:
        """The frames at the head, oldest first, while each waits for nothing that may still come."""
        out: list[Joined] = []
        newest: int = max(self._newest_tracklets, self._newest_crops)
        for s in sorted(self.frames):
            halves: _Halves = self.frames[s]
            waits: bool = ((halves.tracklets is None and self._newest_tracklets < s)
                           or (halves.slots is None and self._newest_crops < s))
            if waits and s >= newest - self.keep:
                break
            del self.frames[s]
            self._newest_out = s
            if halves.tracklets is None:
                continue
            slots: dict[int, int] | None = halves.slots
            if slots is None:                           # its crop list never came: the tracklets go on without slots
                self._count_dropped(1)
                out.append((halves.timestamp, halves.tracklets))
            else:
                self.joined += 1
                out.append((halves.timestamp, [replace(t, track_id=slots.get(t.id)) for t in halves.tracklets]))
        return out
