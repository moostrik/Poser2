"""RecordingJoin: a join, the samples of one capture brought together for the recorder, a stream per track header.
Every capture waits for its samples in the order of capture, and a newer capture never ends the wait.

Each camera is matched apart: one camera's samples never wait for another's. A capture is made by its first
completing track's sample (the headers' first that completes, the camera's color) and complete once every track that
completes a capture has its sample at that capture time (`CaptureStream`). A completing track whose sample never comes
(a later one came, or the capture waited past `KEPT`) is left out of the capture, which the recorder fills with an
empty picture of its format, so a chunk's pictures and captures still count alike; before such a track's first sample
nothing is recorded. A completing sample whose capture never came is not written. Then a capture waits for each track
that follows it. No wait is timed: a sample of a later capture says that this capture's will not come. Then the capture
goes out without it, so a recording loses nothing it got. What a later sample settles is not counted: it was lost
upstream, where it is counted. A camera's captures go out in order: one still waiting holds the newer ones behind it, at
most `KEPT` of them, beyond which the oldest goes out without what it waits for.

A track of a camera that has sent nothing while `KEPT` of its captures were made, since its last sample or since the
recording's start, is silent: no capture waits for it, until its next sample. What nothing upstream counts, a capture
that went without a silent track or past `KEPT`, or was let go before a silent completing track's first sample, goes to
the missing callbacks by camera and track (`add_missing_callback`); a track going silent and sending again goes to the
silence callbacks (`add_silence_callback`).

The submits only queue what they take, on the threads they come on, in one inbox that is not bounded. The join's own
thread (`utils.Stage`) matches the samples in the order they came and hands the captures on. A sample before `start` is
an error; one after `stop` is let go."""

import logging
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum, auto
from threading import Event, Lock
from typing import Any, Callable, TypeAlias

from modules.utils import Broadcast, CaptureStream, Stage

from .track import CaptureRole, Sample, TrackHeader

logger = logging.getLogger(__name__)

KEPT: int = 16      # samples of each track kept, and captures waiting, per camera


@dataclass(frozen=True)
class RecordedCapture:
    """One capture as the recorder writes it: its camera, its capture time and its samples by track; a track whose
    sample never came is absent. One sample may fill several tracks."""
    cam_id: int
    timestamp: float
    samples: dict[str, Sample]

    @property
    def unique(self) -> list[Sample]:
        """Its samples, each once."""
        found: dict[int, Sample] = {}
        for sample in self.samples.values():
            found.setdefault(id(sample), sample)
        return list(found.values())

    @property
    def nbytes(self) -> int:
        """The bytes it holds in a queue."""
        return sum(sample.nbytes for sample in self.unique)


RecordedCaptureCallback: TypeAlias = Callable[[RecordedCapture], None]
MissingCallback: TypeAlias = Callable[[int, str], None]             # (cam_id, track): a capture went without it
SilenceCallback: TypeAlias = Callable[[int, str, bool], None]       # (cam_id, track, silent): it went silent, or sends again


class _ItemKind(IntEnum):
    """What an item in the join's inbox is."""
    SAMPLE = 0
    FLUSH = auto()      # an Event, set once every capture waiting has gone out
    RESET = auto()      # an Event, set once nothing is kept
    SETTLE = auto()     # an Event, set once every item queued before it is matched


@dataclass
class _Waiting:
    """A complete capture and the samples it got as they came, kept with it so newer ones cannot push them out."""
    timestamp: float
    samples: dict[str, Sample]


@dataclass
class _Camera:
    """One camera's streams, waiting captures, the capture time of each track's first sample and what its silence is
    counted by; its lock guards what `waiting` reads."""
    cam_id: int
    streams: dict[str, CaptureStream[Sample]]
    lock: Lock = field(default_factory=Lock)
    last: float = float('-inf')                         # the capture time of its last complete capture
    first: dict[str, float] = field(default_factory=dict)     # each track's first sample's capture time
    waiting: deque[_Waiting] = field(default_factory=deque)
    made: int = 0                                       # its captures made: the first completing track's samples
    seen: dict[str, int] = field(default_factory=dict)  # `made` at each track's last sample
    silent: set[str] = field(default_factory=set)       # the tracks it has said are silent


def _later(stream: CaptureStream, timestamp: float) -> bool:
    """A sample of a capture after `timestamp` has come: the stream is past it."""
    newest: float | None = stream.newest()
    return newest is not None and newest > timestamp


class RecordingJoin:
    """See the module docstring. Its own thread is a `utils.Stage` with an unbounded inbox: a recording loses no sample
    it got."""

    def __init__(self, headers: Sequence[TrackHeader]) -> None:
        """`headers`: every camera's tracks; the first that completes a capture makes it."""
        self.completes: list[str] = [header.name for header in headers if header.role == CaptureRole.COMPLETES]
        self.follows: list[str] = [header.name for header in headers if header.role == CaptureRole.FOLLOWS]
        if not self.completes:
            raise ValueError('a recording needs a track that completes its captures')
        self._anchor: str = self.completes[0]
        self._cameras_lock: Lock = Lock()
        self._cameras: dict[int, _Camera] = {}
        self._callbacks: Broadcast[[RecordedCapture]] = Broadcast(name='RecordingJoin capture')
        self._missing_callbacks: Broadcast[[int, str]] = Broadcast(name='RecordingJoin missing')
        self._silence_callbacks: Broadcast[[int, str, bool]] = Broadcast(name='RecordingJoin silence')
        self._missed: list[tuple[int, str]] = []                # what nothing upstream counts, to hand on: the join's thread's
        self._silences: list[tuple[int, str, bool]] = []        # the tracks gone silent or back, to hand on: likewise
        self._stage: Stage[tuple[_ItemKind, Any]] = Stage('RecordingJoin', job=self._run, size=None)

    def add_capture_callback(self, callback: RecordedCaptureCallback) -> None:
        self._callbacks.add_callback(callback)

    def add_missing_callback(self, callback: MissingCallback) -> None:
        self._missing_callbacks.add_callback(callback)

    def add_silence_callback(self, callback: SilenceCallback) -> None:
        self._silence_callbacks.add_callback(callback)

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        """The thread ends; what still waits in the inbox is let go and logged, and a wait on it returns."""
        self._stage.stop()

    def _run(self, item: tuple[_ItemKind, Any]) -> None:
        kind, value = item
        try:
            self._take(kind, value)
        finally:
            if kind != _ItemKind.SAMPLE:
                value.set()             # nobody waits forever on an item that failed

    def _queue(self, kind: _ItemKind, value: Any) -> None:
        """Into the inbox. Before `start` an error; after `stop` let go."""
        self._stage.submit((kind, value))

    def _done(self, kind: _ItemKind) -> None:
        """Queue an item of `kind` and return once it is taken, or once the join stopped."""
        done: Event = Event()
        self._queue(kind, done)
        while not done.wait(0.05):
            if not self._stage.running:
                return

    def reset(self) -> None:
        """A new recording: nothing kept, nothing waiting."""
        self._done(_ItemKind.RESET)

    def settle(self) -> None:
        """Return once every item submitted before is matched."""
        self._done(_ItemKind.SETTLE)

    def _camera(self, cam_id: int) -> _Camera:
        with self._cameras_lock:
            camera: _Camera | None = self._cameras.get(cam_id)
            if camera is None:
                camera = self._cameras[cam_id] = _Camera(cam_id, {name: CaptureStream(KEPT) for name in (*self.completes, *self.follows)})
            return camera

    @property
    def queued(self) -> int:
        """The items in the inbox, not taken by the join's thread yet."""
        return self._stage.waiting

    @property
    def waiting(self) -> int:
        """The items queued and not matched yet, and the captures complete and waiting for the tracks that follow
        them, over every camera."""
        total: int = self._stage.waiting
        with self._cameras_lock:
            cameras: list[_Camera] = list(self._cameras.values())
        for camera in cameras:
            with camera.lock:
                total += len(camera.waiting)
        return total

    # ── Inputs: each queues and returns ───────────────────────────────

    def submit(self, sample: Sample) -> None:
        self._queue(_ItemKind.SAMPLE, sample)

    def flush(self) -> None:
        """Send out every capture waiting, without the samples that have not come: the recording ends. Returns once
        they have gone out."""
        self._done(_ItemKind.FLUSH)

    # ── Matching, on the join's thread ────────────────────────────────

    def _take(self, kind: _ItemKind, value: Any) -> None:
        if kind == _ItemKind.RESET:
            with self._cameras_lock:
                self._cameras = {}
            return
        if kind == _ItemKind.SETTLE:
            return
        if kind == _ItemKind.FLUSH:
            with self._cameras_lock:
                cameras: list[_Camera] = list(self._cameras.values())
            for flushed in cameras:
                with flushed.lock:
                    released: list[RecordedCapture] = self._release(flushed, force=True)
                self._emit(released)
            return
        self._take_sample(value)

    def _take_sample(self, sample: Sample) -> None:
        camera: _Camera = self._camera(sample.cam_id)
        with camera.lock:
            completes: bool = False
            for track in sample.tracks:
                stream: CaptureStream[Sample] | None = camera.streams.get(track)
                if stream is None:
                    continue
                if track == self._anchor:
                    camera.made += 1
                camera.seen[track] = camera.made
                camera.first.setdefault(track, sample.timestamp)
                pushed: tuple[float, Sample] | None = stream.add(sample.timestamp, sample)
                if track == self._anchor and pushed is not None and pushed[0] > camera.last:
                    self._give_up(camera, *pushed)      # waited past `KEPT` for what completes it
                completes |= track in self.completes
            self._update_silence(camera)
            if completes:
                self._complete(camera)
            captures: list[RecordedCapture] = self._release(camera, force=False)
        self._emit(captures)
        missed, self._missed = self._missed, []
        silences, self._silences = self._silences, []
        for cam_id, track, silent in silences:
            self._silence_callbacks(cam_id, track, silent)
        for cam_id, track in missed:
            self._missing_callbacks(cam_id, track)

    def _silent(self, camera: _Camera, name: str) -> bool:
        """The track has sent nothing while `KEPT` of the camera's captures were made; never the first completing
        track, which makes them."""
        return name != self._anchor and camera.made - camera.seen.get(name, 0) >= KEPT

    def _update_silence(self, camera: _Camera) -> None:
        """Each track that went silent or sends again since the camera's last sample, to hand on."""
        for name in (*self.completes, *self.follows):
            silent: bool = self._silent(camera, name)
            if silent != (name in camera.silent):
                if silent:
                    camera.silent.add(name)
                else:
                    camera.silent.discard(name)
                self._silences.append((camera.cam_id, name, silent))

    def _parts(self, camera: _Camera, timestamp: float) -> dict[str, Sample | None]:
        return {name: camera.streams[name].at(timestamp) for name in self.completes}

    def _give_up(self, camera: _Camera, timestamp: float, anchor: Sample) -> None:
        """A capture whose anchor was pushed out of its stream: it goes without what has not come."""
        self._take_capture(camera, timestamp, self._parts(camera, timestamp) | {self._anchor: anchor}, past_kept=True)

    def _complete(self, camera: _Camera) -> None:
        """The camera's captures newer than its last, oldest first, into its waiting line: each once its completing
        tracks are in, their streams are past it, or they are silent."""
        for timestamp, _ in list(camera.streams[self._anchor]):
            if timestamp <= camera.last:
                continue
            parts: dict[str, Sample | None] = self._parts(camera, timestamp)
            missing: list[str] = [name for name, sample in parts.items() if sample is None]
            if missing and not all(_later(camera.streams[name], timestamp) or self._silent(camera, name) for name in missing):
                break
            self._take_capture(camera, timestamp, parts)

    def _take_capture(self, camera: _Camera, timestamp: float, parts: dict[str, Sample | None], past_kept: bool = False) -> None:
        """A capture into the waiting line, what it has of its completing tracks; before a missing track's first sample
        it is let go. Each missing track no later sample settles, silent or waited for past `KEPT`, is missed."""
        unsettled: list[str] = [name for name, sample in parts.items()
                                if sample is None and not _later(camera.streams[name], timestamp)]
        self._missed += [(camera.cam_id, name) for name in unsettled if past_kept or self._silent(camera, name)]
        for name in self.completes:
            camera.streams[name].take_through(timestamp)     # a sample before it lost its capture upstream
        camera.last = timestamp
        if any(sample is None and camera.first.get(name, math.inf) > timestamp for name, sample in parts.items()):
            return
        camera.waiting.append(_Waiting(timestamp, {name: sample for name, sample in parts.items() if sample is not None}))

    def _release(self, camera: _Camera, force: bool) -> list[RecordedCapture]:
        """The captures at the head of the camera's line whose following samples are in, whose streams are past
        them, or whose tracks are silent."""
        for waiting in camera.waiting:      # the samples come in the waiting captures' streams kept with them
            for name in self.follows:
                if name not in waiting.samples:
                    found: Sample | None = camera.streams[name].at(waiting.timestamp)
                    if found is not None:
                        waiting.samples[name] = found
        captures: list[RecordedCapture] = []
        while camera.waiting:
            head: _Waiting = camera.waiting[0]
            due: list[str] = [name for name in self.follows
                              if name not in head.samples and not _later(camera.streams[name], head.timestamp)]
            waits: bool = any(not self._silent(camera, name) for name in due)
            if not force and len(camera.waiting) <= KEPT and waits:
                break
            if not force:                   # each one it goes without is silent, or was waited for past `KEPT`
                self._missed += [(camera.cam_id, name) for name in due]
            camera.waiting.popleft()
            for name in self.follows:
                camera.streams[name].take_through(head.timestamp)
            anchor: Sample = head.samples[self._anchor]
            captures.append(RecordedCapture(anchor.cam_id, head.timestamp, head.samples))
        return captures

    def _emit(self, captures: list[RecordedCapture]) -> None:
        for capture in captures:
            self._callbacks(capture)
