"""The join of the pose pipeline's tracklets and its crop lists per frame, which name the players' slots, and its
receiver on the host, which hands the joined tracklets on as the contract's, with the players the crop lists hold."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

import depthai as dai

from modules.utils import DropWarning

from .. import CameraCrop, CameraPlayers, CameraTracklet, named_tracklets
from ..oak_device import SequenceGaps, camera_tracklet, capture_time

from .pose_crop import unpack_crops
from .tracker import TrackletEmit

# a frame's capture time, its tracklets, each with its slot, and its crop list; None where the list never came
Joined = tuple[float, list[CameraTracklet], list[CameraCrop] | None]


@dataclass
class _Halves:
    """One frame's two streams as they come in: its tracklets, and its crop list; None until that stream's message is
    in. `timestamp` is the frame's capture time, from either."""
    timestamp: float
    tracklets: list[CameraTracklet] | None = None
    crops: list[CameraCrop] | None = None


class SlotJoin:
    """Puts each frame's slots on its tracklets, by the frame's sequence number and the player's device id, and hands the
    frames on in capture order: a frame waits for both halves, and the newer ones wait behind it. Each stream is in
    capture order, so a half still missing once its stream brought a newer frame's never comes, nor does one older
    than `keep` newer frames: the frame goes out with what it has, its tracklets without slots counted once
    (`on_dropped`); a frame whose tracklets never came lost them upstream, goes out with nothing and is not counted. A half
    that comes after its frame went out is turned away. The two halves come on two threads; the frames are kept
    under a lock, and `on_dropped` gets each increase of the count under it."""

    def __init__(self, keep: int = 8, on_dropped: Callable[[int], None] | None = None) -> None:
        self.keep: int = keep
        self.on_dropped: Callable[[int], None] | None = on_dropped
        self._lock: Lock = Lock()
        self.frames: dict[int, _Halves] = {}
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
        """The crop list of frame `seq`, captured at `timestamp`; the frames that go out after it, in order."""
        with self._lock:
            halves: _Halves | None = self._frame(seq, timestamp)
            if halves is None:
                return []
            halves.crops = crops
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
        if self.on_dropped is not None:
            self.on_dropped(count)

    def _release(self) -> list[Joined]:
        """The frames at the head, oldest first, while each waits for nothing that may still come."""
        out: list[Joined] = []
        newest: int = max(self._newest_tracklets, self._newest_crops)
        for s in sorted(self.frames):
            halves: _Halves = self.frames[s]
            waits: bool = ((halves.tracklets is None and self._newest_tracklets < s)
                           or (halves.crops is None and self._newest_crops < s))
            if waits and s >= newest - self.keep:
                break
            del self.frames[s]
            self._newest_out = s
            if halves.tracklets is None:
                continue
            crops: list[CameraCrop] | None = halves.crops
            if crops is None:                           # its crop list never came: the tracklets go on without slots
                self._count_dropped(1)
                out.append((halves.timestamp, halves.tracklets, None))
            else:
                self.joined += 1
                out.append((halves.timestamp, named_tracklets(halves.tracklets, crops), crops))
        return out


class SlotJoinReceiver:
    """The host's end of the pose pipeline's tracklets and crop lists: each frame's tracklets with their slots
    (`SlotJoin`), with the capture time of the frame they were found in and the players the crop lists hold
    (`CameraPlayers`), to `emit`, in capture order. A frame whose crop list never came goes on without slots, counted
    into `tracklet_drops`; each crop list is numbered as its frame, so a number skipped is a list dropped, counted into
    `crop_drops`. The two streams come on two threads; the join hands its frames on one at a time."""

    def __init__(self, cam_id: int, tracklet_drops: DropWarning, crop_drops: DropWarning, emit: TrackletEmit) -> None:
        self.cam_id: int = cam_id
        self.tracklet_drops: DropWarning = tracklet_drops
        self.crop_drops: DropWarning = crop_drops
        self._emit: TrackletEmit = emit
        self._clock_offset: float = 0.0
        self.join: SlotJoin = SlotJoin(on_dropped=tracklet_drops.add)
        self.players: CameraPlayers = CameraPlayers()
        self._lock: Lock = Lock()           # the join's two threads hand its frames on one at a time, in order
        self._crop_gaps: SequenceGaps = SequenceGaps(f'cam {cam_id} crops')

    def open(self, clock_offset: float) -> None:
        """A new pipeline, stamped through the device's `clock_offset`, which numbers its frames anew: the join and
        the players emptied, the crop lists counted from the first."""
        self._clock_offset = clock_offset
        self.join.clear()
        with self._lock:
            self.players.clear()
        self._crop_gaps = SequenceGaps(f'cam {self.cam_id} crops')

    def tracklets(self, name: str, msg: dai.Tracklets) -> None:
        """The tracklet queue's callback: the tracklets wait in the join for their frame's crop list."""
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg, self._clock_offset)
        tracklets: list[CameraTracklet] = [camera_tracklet(t, self.cam_id, timestamp) for t in msg.tracklets]
        with self._lock:
            for frame_time, joined, crops in self.join.put_tracklets(msg.getSequenceNum(), timestamp, tracklets):
                self._hand_on(joined, frame_time, arrival, crops)
        self.tracklet_drops.warn(arrival)

    def crops(self, name: str, msg: dai.Buffer) -> None:
        """The crop list queue's callback: one frame's crop list, ahead of its poses, its players' slots to the join."""
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg, self._clock_offset)
        self.crop_drops.add(self._crop_gaps.count(msg.getSequenceNum()))
        self.crop_drops.warn(arrival)
        crops: list[CameraCrop] = unpack_crops(bytes(msg.getData()))
        with self._lock:
            for frame_time, joined, held in self.join.put_crops(msg.getSequenceNum(), timestamp, crops):
                self._hand_on(joined, frame_time, arrival, held)
        self.tracklet_drops.warn(arrival)

    def _hand_on(self, tracklets: list[CameraTracklet], timestamp: float, arrival: float,
                 crops: list[CameraCrop] | None) -> None:
        """A joined frame, under the lock, with the players after it."""
        self._emit(tracklets, timestamp, arrival, self.players.update(tracklets, crops))
