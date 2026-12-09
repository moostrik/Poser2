"""The hand-over of a play's captures: each camera's capture out once all its picture tracks are in, as one `Capture`
with its capture on the play's clock, its pictures by track with their recorded latencies (a picture recorded as never
come is left out), the samples of the line tracks the app needs at its recorded time, and its chunk's headers. Before a camera's first capture of the player goes out, the info callbacks get
it: what a source sets up from (the headers' info, the first tilt and roll).

The tracks' readers call `submit_frame` on their own threads. Each camera is handed over apart, under its own lock,
as live: one camera's captures never wait for another's. A camera's captures leave in their order, the chunk's and
then the frame's, and the chunk after the one playing plays beside it (`follow`) while the first ends; a capture older
than one gone out is dropped, as are pictures left without their other tracks, at the chunk's end too, all counted
(`take_dropped`); a jump clears the waiting pictures uncounted. How
far the cameras are apart in recorded time is `drift`."""

import logging
from collections import defaultdict
from threading import Lock
from time import perf_counter
from typing import Protocol

from modules.utils import Broadcast

from ..capture import Capture, CaptureCallback, SourceFrame
from ..chunk import CaptureLine, LineTrack
from ..track import LineSample, Picture, TrackHeader
from .play_clock import PlayClock

logger = logging.getLogger(__name__)


class HandOverReaders(Protocol):
    """A chunk's readers as the hand-over sees them: the chunk's number, each camera's picture tracks, a capture's
    line, the line tracks, the headers held and the clock (`ChunkReaders`)."""
    @property
    def chunk(self) -> int: ...
    @property
    def tracks(self) -> dict[int, set[str]]: ...
    @property
    def clock(self) -> PlayClock: ...
    def capture_line(self, cam_id: int, frame_id: int) -> CaptureLine | None: ...
    def lines(self, cam_id: int) -> dict[str, LineTrack]: ...
    def held(self, cam_id: int) -> dict[str, TrackHeader]: ...


class FrameHandOver:
    def __init__(self) -> None:
        self._capture_callbacks: Broadcast[[Capture]] = Broadcast(name='Player capture')
        self._info_callbacks: Broadcast[[Capture]] = Broadcast(name='Player info')
        self._lock: Lock = Lock()                   # the chunks handed over and the counts
        self._camera_locks: dict[int, Lock] = defaultdict(Lock)     # one camera's captures out at a time, in order
        self._readers: dict[int, HandOverReaders] = {}      # the chunks whose captures go out, by number
        self._waiting: dict[int, dict[tuple[int, int], dict[str, Picture]]] = defaultdict(dict)
        self._handed_over: dict[int, tuple[int, int]] = {}  # each camera's last capture gone out: (chunk, frame)
        self._recorded: dict[int, float] = {}               # and its recorded capture time
        self._informed: set[int] = set()                    # the cameras whose info went out
        self._dropped: int = 0                      # pictures dropped, unpaired or out of order, since taken

    def add_capture_callback(self, callback: CaptureCallback) -> None:
        self._capture_callbacks.add_callback(callback)

    def add_info_callback(self, callback: CaptureCallback) -> None:
        self._info_callbacks.add_callback(callback)

    def start(self, readers: HandOverReaders | None, follows: bool = False) -> None:
        """Hand over the captures of `readers`' chunk from here, and of no other; None hands over none. `follows`: the
        chunk comes after the one that played, and the captures still waiting for a picture are dropped and counted;
        else it is a jump, and they are cleared uncounted."""
        with self._lock:
            self._readers = {readers.chunk: readers} if readers is not None else {}
            if follows:
                self._dropped += sum(len(cam_pictures) for cam_pictures in self._waiting.values())
            self._waiting.clear()
            self._handed_over.clear()
            self._recorded.clear()

    def follow(self, readers: HandOverReaders) -> None:
        """Hand over `readers`' chunk too, the one after the chunk playing: its captures go out after that chunk's."""
        with self._lock:
            self._readers[readers.chunk] = readers

    def retire(self, readers: HandOverReaders) -> None:
        """The chunk of `readers` ended: none of its captures go out any more."""
        with self._lock:
            if self._readers.get(readers.chunk) is readers:
                del self._readers[readers.chunk]

    def handed_over(self, cam_id: int) -> tuple[int, int] | None:
        """A camera's last capture gone out since the start, as (chunk, frame); None before one did."""
        with self._lock:
            return self._handed_over.get(cam_id)

    @property
    def drift(self) -> float:
        """How far apart the cameras' last captures gone out were captured, in ms."""
        with self._lock:
            times: list[float] = list(self._recorded.values())
        return (max(times) - min(times)) * 1000.0 if len(times) > 1 else 0.0

    def take_dropped(self) -> int:
        """The pictures dropped since the last call: left without their other tracks, or older than one gone out."""
        with self._lock:
            dropped, self._dropped = self._dropped, 0
        return dropped

    def resend(self, captures: list[Capture]) -> None:
        """Captures gone out before, out again as they are (`BackBuffer.moment`), on the caller's thread; none of a
        play is handed over at the same time."""
        for capture in captures:
            self._capture_callbacks(capture)

    def submit_frame(self, cam_id: int, track: str, picture: Picture, chunk_id: int, frame_id: int) -> None:
        """A track's picture as its reader decoded it, on its reader's thread (`ChunkFrameCallback`)."""
        with self._lock:
            readers: HandOverReaders | None = self._readers.get(chunk_id)
        if readers is None:
            return
        key: tuple[int, int] = (chunk_id, frame_id)

        with self._camera_locks[cam_id]:
            with self._lock:
                cam_pictures: dict[tuple[int, int], dict[str, Picture]] = self._waiting[cam_id]
                cam_pictures.setdefault(key, {})[track] = picture
                if any(t not in cam_pictures[key] for t in readers.tracks.get(cam_id, ())):
                    return
                stale: list[tuple[int, int]] = [k for k in cam_pictures if k < key]
                for k in stale:
                    del cam_pictures[k]
                self._dropped += len(stale)
                pictures: dict[str, Picture] = cam_pictures.pop(key)
                if key <= self._handed_over.get(cam_id, (-1, -1)):
                    self._dropped += 1
                    return          # a capture older than one gone out: the order holds
                self._handed_over[cam_id] = key
                informs: bool = cam_id not in self._informed
                self._informed.add(cam_id)

            line: CaptureLine | None = readers.capture_line(cam_id, frame_id)
            timestamp: float | None = readers.clock.capture(cam_id, frame_id)
            lines: dict[str, LineSample] = {}
            latencies: dict[str, float | None] = {name: None for name in pictures}
            if line is not None:
                pictures = {name: picture for name, picture in pictures.items() if name in line.latencies}
                latencies = {name: line.latencies[name] for name in pictures}
                with self._lock:
                    self._recorded[cam_id] = line.timestamp
                for name, line_track in readers.lines(cam_id).items():
                    sample: LineSample | None = line_track.sample(line)
                    if sample is not None:
                        lines[name] = sample
            capture: Capture = Capture(cam_id, timestamp if timestamp is not None else perf_counter(),
                                       SourceFrame(chunk_id, frame_id), pictures, latencies, lines, readers.held(cam_id))
            if informs:
                self._info_callbacks(capture)
            self._capture_callbacks(capture)
