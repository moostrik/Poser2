"""RecordingJoin: a join, the color frame, its depth, the camera's tracklets and the host's poses of one capture,
brought together for the recorder. Every capture waits for its items in the order of capture, and a newer capture never
ends the wait.

Each camera is matched apart: one camera's items never wait for another's. A capture is complete with its
color frame and, when depth is recorded and the camera sends it, its depth, matched by capture time
(`CaptureStream`); a camera that sent no depth while `KEPT` color frames came is a color-only camera, recorded without
depth. Then a capture waits for its tracklets, once the camera has sent any, and for its poses, once the app says per
frame whether poses were asked for it and whether they come (`expect_poses`); a frame nobody asked poses for, or with
nobody in it, does not wait for them. No wait is timed: an item of a later frame says that this frame's item will not come. Then the capture goes
out without it, so a recording loses nothing it got. A color frame whose depth never came (a later depth came, or it
waited past `KEPT`) goes out with an empty depth (0, no depth; confidence 0) made from the camera's last depth, so a
chunk's color, depth and metadata still count alike; before a camera's first depth nothing is recorded. A depth whose
color frame never came is not written, as a capture needs its color frame. What never came is not counted: it was
lost upstream, where it is counted. A camera's captures go out in order: one still waiting holds the newer ones behind
it, at most `KEPT` of them, beyond which the oldest goes out without what it waits for.

The submits only queue what they take, on the threads they come on, in one inbox that is not bounded. The join's own
thread (`utils.Stage`) matches the items in the order they came and hands the captures on. An item before `start` is an
error; one after `stop` is let go."""

import logging
from collections import deque
from dataclasses import dataclass, field, replace
from enum import IntEnum, auto
from threading import Event, Lock
from typing import Any, Callable, TypeAlias

import numpy as np

from modules.camera import CameraFrame, CameraTracklets, FrameType
from modules.pose import BBox, FrameDict, Points2D
from modules.utils import Broadcast, CaptureStream, Rect, Stage

from .chunk import PoseArrays

logger = logging.getLogger(__name__)

KEPT: int = 16      # frames of each item kept, and captures waiting, per camera


@dataclass(frozen=True)
class FramePoses:
    """The host's poses of one camera's frame, as the recorder keeps them: `timestamp` the frame's capture,
    `arrival` the moment the poses were handed to the recorder, `poses` by track_id (`chunk.PoseArrays`)."""
    cam_id: int
    timestamp: float
    poses: PoseArrays
    arrival: float


def pose_arrays(frames: FrameDict) -> dict[int, tuple[float, PoseArrays]]:
    """The poses per camera: their frame's capture time and each pose's box and points, NaN where they are missing."""
    by_cam: dict[int, tuple[float, PoseArrays]] = {}
    for track_id, frame in frames.items():
        points: Points2D = frame[Points2D]
        rect: Rect = frame[BBox].to_rect()
        box: np.ndarray = np.array([rect.x, rect.y, rect.width, rect.height], dtype=np.float32)
        arrays: np.ndarray = np.column_stack((points.values, points.scores)).astype(np.float32)
        timestamp, cam_poses = by_cam.get(frame.cam_id, (frame.timestamp, {}))
        cam_poses[track_id] = (box, arrays)
        by_cam[frame.cam_id] = (max(timestamp, frame.timestamp), cam_poses)
    return by_cam


def frame_poses(frames: FrameDict, arrival: float) -> list[FramePoses]:
    """The RAW stage's poses as the recorder keeps them, one per camera, handed over at `arrival`."""
    return [FramePoses(cam_id, timestamp, poses, arrival) for cam_id, (timestamp, poses) in pose_arrays(frames).items()]


@dataclass(frozen=True)
class RecordedCapture:
    """One capture as the recorder writes it: the color frame, its depth (None without depth recorded or sent), the
    camera's tracklets of it and the host's poses of it (None when none came); `asked` says poses were asked for it, so
    with none they name nobody."""
    video: CameraFrame
    depth: CameraFrame | None
    tracklets: CameraTracklets | None
    poses: FramePoses | None = None
    asked: bool = False

    @property
    def nbytes(self) -> int:
        """The bytes of its images: what it holds in a queue."""
        depth: int = 0
        if self.depth is not None:
            depth = self.depth.image.nbytes + (self.depth.confidence.nbytes if self.depth.confidence is not None else 0)
        return self.video.image.nbytes + depth


RecordedCaptureCallback: TypeAlias = Callable[[RecordedCapture], None]


class _ItemKind(IntEnum):
    """What an item in the join's inbox is."""
    FRAME = 0
    TRACKLETS = auto()
    ASKED = auto()      # (cam_id, timestamp, _Ask): whether poses were asked for a frame and whether they come
    POSES = auto()      # (the app's poses, arrival), packed on the join's thread
    FLUSH = auto()      # an Event, set once every capture waiting has gone out
    RESET = auto()      # an Event, set once nothing is kept
    SETTLE = auto()     # an Event, set once every item queued before it is matched


@dataclass(frozen=True)
class _Ask:
    """What the app says of a frame's poses: whether they were asked, and whether they come (nobody in it: they do
    not)."""
    asked: bool
    coming: bool


NOT_ASKED: _Ask = _Ask(False, False)


@dataclass
class _Waiting:
    """A complete capture and the items it got as they came, kept with it so newer items cannot push them out."""
    video: CameraFrame
    depth: CameraFrame | None
    tracklets: CameraTracklets | None = None
    ask: _Ask | None = None             # what the app says of its frame's poses; None until it does
    poses: FramePoses | None = None


@dataclass
class _Camera:
    """One camera's items, waiting captures and what it has shown it sends; its lock guards what `waiting` reads."""
    lock: Lock = field(default_factory=Lock)
    videos: CaptureStream[CameraFrame] = field(default_factory=lambda: CaptureStream(KEPT))
    depths: CaptureStream[CameraFrame] = field(default_factory=lambda: CaptureStream(KEPT))
    tracklets: CaptureStream[CameraTracklets] = field(default_factory=lambda: CaptureStream(KEPT))
    asks: CaptureStream[_Ask] = field(default_factory=lambda: CaptureStream(KEPT))
    poses: CaptureStream[FramePoses] = field(default_factory=lambda: CaptureStream(KEPT))
    last: float = float('-inf')                         # the capture time of its last complete capture
    last_depth: CameraFrame | None = None               # its last depth, the pattern of an empty one
    sends_depth: bool = False
    color_only: bool = False                            # it sent no depth while `KEPT` color frames came
    sends_tracklets: bool = False
    asks_poses: bool = False                            # the app says per frame whether it asked poses
    waiting: deque[_Waiting] = field(default_factory=deque)


def _empty_depth(depth: CameraFrame, timestamp: float) -> CameraFrame:
    """A depth with nothing in it (0, no depth; confidence 0) on `depth`'s view, captured at `timestamp`."""
    return replace(depth, image=np.zeros_like(depth.image), timestamp=timestamp, arrival=None,
                   confidence=np.zeros(depth.image.shape, np.uint8))


def _later(stream: CaptureStream, timestamp: float) -> bool:
    """An item of a frame captured after `timestamp` has come: the stream is past it."""
    newest: float | None = stream.newest()
    return newest is not None and newest > timestamp


class RecordingJoin:
    """See the module docstring. Its own thread is a `utils.Stage` with an unbounded inbox: a recording loses no item
    it got."""

    def __init__(self, with_depth: bool) -> None:
        self.with_depth: bool = with_depth
        self._cameras_lock: Lock = Lock()
        self._cameras: dict[int, _Camera] = {}
        self._expected: dict[int, tuple[bool, bool]] = {}      # each camera's items said ahead: (tracklets, poses)
        self._callbacks: Broadcast[[RecordedCapture]] = Broadcast(name='RecordingJoin capture')
        self._stage: Stage[tuple[_ItemKind, Any]] = Stage('RecordingJoin', job=self._run, size=None)

    def add_capture_callback(self, callback: RecordedCaptureCallback) -> None:
        self._callbacks.add_callback(callback)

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
            if kind in (_ItemKind.FLUSH, _ItemKind.RESET, _ItemKind.SETTLE):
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

    def expect_tracks(self, cam_id: int, tracklets: bool, poses: bool) -> None:
        """Whether a camera sends tracklets and the app says per image whether it asked poses, kept across
        recordings: its first capture then waits for them as every later one does."""
        with self._cameras_lock:
            self._expected[cam_id] = (tracklets, poses)

    def _camera(self, cam_id: int) -> _Camera:
        with self._cameras_lock:
            camera: _Camera | None = self._cameras.get(cam_id)
            if camera is None:
                tracklets, poses = self._expected.get(cam_id, (False, False))
                camera = self._cameras[cam_id] = _Camera(sends_tracklets=tracklets, asks_poses=poses)
            return camera

    @property
    def queued(self) -> int:
        """The items in the inbox, not taken by the join's thread yet."""
        return self._stage.waiting

    @property
    def waiting(self) -> int:
        """The items queued and not matched yet, and the captures complete and waiting for their tracklets or
        poses, over every camera."""
        total: int = self._stage.waiting
        with self._cameras_lock:
            cameras: list[_Camera] = list(self._cameras.values())
        for camera in cameras:
            with camera.lock:
                total += len(camera.waiting)
        return total

    # ── Inputs: each queues and returns ───────────────────────────────

    def submit_frame(self, frame: CameraFrame) -> None:
        if frame.kind == FrameType.DEPTH and not self.with_depth:
            return
        self._queue(_ItemKind.FRAME, frame)

    def submit_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        self._queue(_ItemKind.TRACKLETS, cam_tracklets)

    def expect_poses(self, cam_id: int, timestamp: float, asked: bool, coming: bool) -> None:
        """Whether poses were asked for the camera's frame captured at `timestamp`, and whether they come."""
        self._queue(_ItemKind.ASKED, (cam_id, timestamp, _Ask(asked, coming)))

    def submit_poses(self, poses: FrameDict, arrival: float) -> None:
        """The RAW stage's poses as they came out, handed over at `arrival`; packed into `FramePoses` on the join's
        thread (`frame_poses`)."""
        self._queue(_ItemKind.POSES, (poses, arrival))

    def flush(self) -> None:
        """Send out every capture waiting, without the items that have not come: the recording ends. Returns once
        they have gone out."""
        self._done(_ItemKind.FLUSH)

    # ── Matching, on the join's thread ────────────────────────────────

    def _take(self, kind: _ItemKind, value: Any) -> None:
        if kind == _ItemKind.RESET:
            with self._cameras_lock:
                self._cameras = {}
            value.set()
            return
        if kind == _ItemKind.SETTLE:
            value.set()
            return
        if kind == _ItemKind.FLUSH:
            with self._cameras_lock:
                cameras: list[_Camera] = list(self._cameras.values())
            for flushed in cameras:
                with flushed.lock:
                    released: list[RecordedCapture] = self._release(flushed, force=True)
                self._emit(released)
            value.set()
            return
        if kind == _ItemKind.POSES:
            for packed in frame_poses(*value):
                self._take_item(_ItemKind.POSES, packed)
            return
        self._take_item(kind, value)

    def _take_item(self, kind: _ItemKind, value: Any) -> None:
        """One camera's item: a frame, its tracklets, whether poses were asked, or its packed poses."""
        cam_id: int = value[0] if kind == _ItemKind.ASKED else value.cam_id
        camera: _Camera = self._camera(cam_id)
        with camera.lock:
            if kind == _ItemKind.FRAME:
                frame: CameraFrame = value
                if frame.kind == FrameType.VIDEO:
                    pushed: tuple[float, CameraFrame] | None = camera.videos.add(frame.timestamp, frame)
                    if pushed is not None:
                        self._without_depth(camera, pushed[1])      # waited past `KEPT` for its depth
                else:
                    camera.sends_depth = True
                    camera.depths.add(frame.timestamp, frame)       # one pushed out unmatched lost its color upstream
                self._complete(camera)
            elif kind == _ItemKind.TRACKLETS:
                camera.tracklets.add(value.timestamp, value)
                camera.sends_tracklets = True
            elif kind == _ItemKind.ASKED:
                _, timestamp, ask = value
                camera.asks.add(timestamp, ask)
                camera.asks_poses = True
            else:
                camera.poses.add(value.timestamp, value)
            captures: list[RecordedCapture] = self._release(camera, force=False)
        self._emit(captures)

    def _without_depth(self, camera: _Camera, video: CameraFrame) -> None:
        """A color frame whose depth never comes, into the camera's waiting line with an empty depth; before the
        camera's first depth, or older than its last capture, it is let go."""
        if camera.last_depth is None or video.timestamp <= camera.last:
            return
        camera.last = video.timestamp
        camera.waiting.append(_Waiting(video, _empty_depth(camera.last_depth, video.timestamp)))

    def _complete(self, camera: _Camera) -> None:
        """The camera's complete captures newer than its last, oldest first, into its waiting line."""
        if self.with_depth and not camera.sends_depth and not camera.color_only and len(camera.videos) >= KEPT:
            camera.color_only = True        # no depth while `KEPT` color frames came: recorded without depth
        complete: list[tuple[float, CameraFrame, CameraFrame | None]] = []
        if self.with_depth and not camera.color_only:
            for depth_time, depth in camera.depths:
                if depth_time > camera.last:
                    video: CameraFrame | None = camera.videos.at(depth_time)
                    if video is not None:
                        complete.append((video.timestamp, video, depth))
        else:
            complete = [(video_time, video, None) for video_time, video in camera.videos if video_time > camera.last]
        for timestamp, video, depth in complete:
            for _, before in camera.videos.take_through(timestamp):        # color frames whose depth never comes
                self._without_depth(camera, before)
            if self.with_depth:
                camera.depths.take_through(timestamp)                       # depths whose color never comes
            camera.last = timestamp
            if depth is not None:
                camera.last_depth = depth
            camera.waiting.append(_Waiting(video, depth))

    def _attach(self, camera: _Camera) -> None:
        """The items come in the waiting captures' streams kept with them, before newer ones can push them out."""
        for waiting in camera.waiting:
            timestamp: float = waiting.video.timestamp
            if waiting.tracklets is None:
                waiting.tracklets = camera.tracklets.at(timestamp)
            if waiting.ask is None:
                waiting.ask = camera.asks.at(timestamp) if camera.asks_poses else NOT_ASKED
            if waiting.ask is not None and waiting.ask.coming and waiting.poses is None:
                waiting.poses = camera.poses.at(timestamp)

    def _release(self, camera: _Camera, force: bool) -> list[RecordedCapture]:
        """The captures at the head of the camera's line whose items are in, or whose streams are past them."""
        self._attach(camera)
        captures: list[RecordedCapture] = []
        waiting: deque[_Waiting] = camera.waiting
        while waiting:
            head: _Waiting = waiting[0]
            timestamp: float = head.video.timestamp
            found_tracklets: CameraTracklets | None = head.tracklets
            tracklets_due: bool = found_tracklets is None and camera.sends_tracklets and not _later(camera.tracklets, timestamp)
            ask: _Ask | None = head.ask
            if ask is None and _later(camera.asks, timestamp):
                ask = NOT_ASKED         # the stream is past it without a word: no image was posed
            found_poses: FramePoses | None = head.poses if ask is not None and ask.coming else None
            poses_due: bool = ask is None or (ask.coming and found_poses is None and not _later(camera.poses, timestamp))
            if not force and len(waiting) <= KEPT and (tracklets_due or poses_due):
                break
            waiting.popleft()
            camera.tracklets.take_through(timestamp)
            camera.poses.take_through(timestamp)
            camera.asks.take_through(timestamp)
            captures.append(RecordedCapture(head.video, head.depth, found_tracklets, found_poses,
                                            ask is not None and ask.asked))
        return captures

    def _emit(self, captures: list[RecordedCapture]) -> None:
        for capture in captures:
            self._callbacks(capture)
