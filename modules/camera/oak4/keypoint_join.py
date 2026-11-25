"""The join of the two-model chain's two streams per frame: the tracker's tracklets and the keypoints the pose
model found in each player's crop."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Lock

import numpy as np

from .. import CameraTracklet

Box = tuple[float, float, float, float]      # xmin, ymin, xmax, ymax normalized to the delivered frame
Joined = tuple[float, list[CameraTracklet]]  # a frame's capture time and its tracklets, each with its keypoints

BOX_MATCH_TOLERANCE: float = 1e-4            # the tracker's source detection is the detection, bit for bit


@dataclass
class _Halves:
    """One frame's two streams as they come in: its tracklets with their source boxes, its boxes with their
    keypoints; None until that stream's message is in. `timestamp` is the frame's capture time, from either."""
    timestamp: float
    tracklets: tuple[list[CameraTracklet], list[Box]] | None = None
    keypoints: tuple[list[Box], list[np.ndarray | None]] | None = None


class KeypointJoin:
    """Puts each frame's keypoints on its tracklets, by the frame's sequence number and the tracklet's source box,
    and hands the frames on in capture order: a frame waits for both halves, and the newer ones wait behind it. A frame
    older than `keep` newer ones goes out with what it has: its tracklets without keypoints, counted once in `dropped`;
    a frame whose tracklets never came lost them upstream, goes out with nothing and is not counted. A half that comes
    after its frame went out is turned away. The two streams come from two output queues, whose callbacks run on two
    threads: the frames and the count are kept under a lock, and `on_dropped` gets each new count under it, so a newer
    count is never written over by an older one."""

    def __init__(self, keep: int = 8, on_dropped: Callable[[int], None] | None = None) -> None:
        self.keep: int = keep
        self.on_dropped: Callable[[int], None] | None = on_dropped
        self._lock: Lock = Lock()
        self.frames: dict[int, _Halves] = {}
        self.dropped: int = 0
        self.joined: int = 0
        self._newest_out: int = -1      # the newest frame number gone out; a half at or below it comes too late

    def put_tracklets(self, seq: int, timestamp: float, tracklets: list[CameraTracklet], boxes: list[Box]) -> list[Joined]:
        """The tracklets of frame `seq`, captured at `timestamp`, each with the box of its source detection; the frames
        that go out after it, in order."""
        with self._lock:
            halves: _Halves | None = self._frame(seq, timestamp)
            if halves is None:
                return []
            halves.tracklets = (tracklets, boxes)
            return self._release(seq)

    def put_keypoints(self, seq: int, timestamp: float, boxes: list[Box], keypoints: list[np.ndarray | None]) -> list[Joined]:
        """The players of frame `seq`, captured at `timestamp`, each box with its keypoints (None when the crop gave
        none); the frames that go out after it, in order."""
        with self._lock:
            halves: _Halves | None = self._frame(seq, timestamp)
            if halves is None:
                return []
            halves.keypoints = (boxes, keypoints)
            return self._release(seq)

    def clear(self) -> None:
        """Empties the join for a new pipeline, whose frame numbers may start again: each frame left with its tracklets
        counts as dropped, and no number is too late any more."""
        with self._lock:
            left: int = sum(1 for halves in self.frames.values() if halves.tracklets is not None)
            self.frames.clear()
            self._newest_out = -1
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
            self.on_dropped(self.dropped)

    def _release(self, seq: int) -> list[Joined]:
        """The frames at the head, oldest first, while each is complete or older than `keep` newer ones."""
        out: list[Joined] = []
        newest: int = max(seq, max(self.frames, default=seq))
        for s in sorted(self.frames):
            halves: _Halves = self.frames[s]
            complete: bool = halves.tracklets is not None and halves.keypoints is not None
            if not complete and s >= newest - self.keep:
                break
            del self.frames[s]
            self._newest_out = s
            if complete:
                self.joined += 1
                out.append((halves.timestamp, _joined(halves)))
            elif halves.tracklets is not None:          # its keypoints never came: the tracklets go on without them
                self._count_dropped(1)
                out.append((halves.timestamp, halves.tracklets[0]))
        return out


def _joined(halves: _Halves) -> list[CameraTracklet]:
    """A complete frame's tracklets, each with the keypoints of its source detection."""
    assert halves.tracklets is not None and halves.keypoints is not None
    tracklets, tracklet_boxes = halves.tracklets
    boxes, keypoints = halves.keypoints
    joined: list[CameraTracklet] = []
    for tracklet, box in zip(tracklets, tracklet_boxes):
        index = match_box(box, boxes)
        points = keypoints[index] if index is not None else None
        joined.append(replace(tracklet, keypoints=points) if points is not None else tracklet)
    return joined


def match_box(box: Box, boxes: list[Box]) -> int | None:
    """The index of `box` among `boxes`, equal within `BOX_MATCH_TOLERANCE`; None when it is not there
    (a tracklet the tracker carries without a detection this frame: LOST, or REMOVED)."""
    for index, candidate in enumerate(boxes):
        if all(abs(a - b) <= BOX_MATCH_TOLERANCE for a, b in zip(box, candidate)):
            return index
    return None
