"""The poses recorded with the video, played back (RECORDING.md, *The recorded poses*). The recorder packs them
(`frame_poses` in `modules/recording/recording_join.py`).

`RecordedPoses` is a producer of poses for -sim: it takes the crop step's poses with their crops (`submit`, a
`crop.SetCallback`) and emits the poses. It hears the player's frames (`set_clip_frame`, a `ClipFrameCallback`) and keeps
each frame's recorded poses by its capture on the play's clock, the stamp the crops give the stage's poses. Each cropped
pose gets its recorded box and points by track_id; one the frame's entry has not, or of a chunk without poses, goes on
with NaN points, and with an empty entry nobody goes on. It says which frames the crop step cuts (`cuts`): those the
recording holds a poses entry for, every one of a chunk without poses.

It is a player: its own thread hands every set on, in order, at the moment the recorded latency gives it, no sooner than
the set before it, an empty set right after that.
"""

import logging
import time
from collections import defaultdict, deque
from threading import Lock, Thread
import numpy as np

from typing import Protocol

from modules.camera import ClipFrame, FrameType
from modules.recording import FrameMetadata, PoseArrays, Track
from modules.pose import BBox, Frame, FrameDict, Points2D, replace
from modules.utils import CaptureStream, DropWarning, Rect, Waker

from ..preprocessing import crop
from .missing_points import without_points
from .pose_set import PoseSetCallbackMixin

logger = logging.getLogger(__name__)

KEPT: int = 32          # recorded frames kept per camera: the stage asks for a frame's poses a few frames after it came


class PoseTrackFeed(Protocol):
    """What the recorded poses need of a player: whether a camera's frames play a track (`modules.recording.Player`)."""
    def plays(self, cam_id: int, track: Track) -> bool: ...


def recorded_pose(frame: Frame, box: np.ndarray, points: np.ndarray) -> Frame:
    """`frame` with the recorded box and points in place of its own; a box that was missing NaN, score 0.0."""
    missing: bool = bool(np.isnan(box).any())
    return replace(frame, {BBox: BBox.create_dummy() if missing else BBox.from_rect(Rect(*(float(v) for v in box))),
                           Points2D: Points2D(values=points[:, :2].copy(), scores=points[:, 2].copy())})


class RecordedPoses(PoseSetCallbackMixin):
    """See the module docstring."""

    def __init__(self, feed: PoseTrackFeed) -> None:
        super().__init__()
        self._feed: PoseTrackFeed = feed
        self._lock: Lock = Lock()
        self._recorded: dict[int, CaptureStream[FrameMetadata]] = defaultdict(lambda: CaptureStream(KEPT))
        self.missed: dict[int, DropWarning] = {}       # per camera, the poses whose track_id the recording has not
        # The sets waiting for their moment, in order: (due, poses, capture times), on this node's thread
        self._waiting: deque[tuple[float, FrameDict, dict[int, float]]] = deque()
        self._last_due: float = float('-inf')           # the newest set's moment, until a jump
        self._waiting_lock: Lock = Lock()
        self._waker: Waker = Waker()
        self._running: bool = False
        self._thread: Thread | None = None

    def start(self) -> None:
        self._running = True
        self._thread = Thread(target=self._send, daemon=True, name='RecordedPoses')
        self._thread.start()

    def stop(self) -> None:
        with self._waiting_lock:
            self._running = False
            self._waiting.clear()
        self._waker.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._thread is None or not self._thread.is_alive():
            self._waker.close()

    def reset(self) -> None:
        with self._waiting_lock:
            self._waiting.clear()
            self._last_due = float('-inf')

    # ── The player's frames ────────────────────────────────────────────

    def set_clip_frame(self, clip: ClipFrame) -> None:
        """A `ClipFrameCallback`, on the player's thread: the frame's recorded poses kept by its capture on the
        play's clock."""
        if clip.kind != FrameType.VIDEO or not isinstance(clip.metadata, FrameMetadata) or clip.timestamp is None:
            return
        with self._lock:
            self._recorded[clip.cam_id].add(clip.timestamp, clip.metadata)

    def clear_waiting(self) -> None:
        """The player's jump callback (a seek, another folder): the poses still waiting, and the frames kept, belong to
        the frames before it, and are dropped."""
        with self._lock:
            for recorded in self._recorded.values():
                recorded.clear()
        self.reset()

    def plays(self, cam_id: int) -> bool:
        """Whether a camera's frames play the poses track."""
        return self._feed.plays(cam_id, Track.POSES)

    # ── The crop step's word ───────────────────────────────────────────

    def cuts(self, cam_id: int, timestamp: float) -> bool:
        """Whether the crop step cuts the camera's image captured at `timestamp`: the recording holds a poses entry for
        it, or no poses at all."""
        if not self.plays(cam_id):
            return True
        metadata: FrameMetadata | None = self._frame(cam_id, timestamp)
        return metadata is not None and metadata.poses is not None

    def _frame(self, cam_id: int, timestamp: float) -> FrameMetadata | None:
        with self._lock:
            return self._recorded[cam_id].at(timestamp)

    # ── The crop step's poses ─────────────────────────────────────────

    def submit(self, cropped: FrameDict, crops: crop.CropImageDict, timestamps: dict[int, float]) -> None:
        """The crop step's poses with their crops: each camera's with its frame's recorded ones, as one set, due their
        recorded latency after their capture."""
        by_cam: dict[int, FrameDict] = defaultdict(dict)
        for track_id, frame in cropped.items():
            by_cam[frame.cam_id][track_id] = frame
        played: FrameDict = {}
        due: float = float('-inf')
        for cam_id, frames in by_cam.items():
            stamp: float = max(frame.timestamp for frame in frames.values())     # the image's capture, the crops' stamp
            metadata: FrameMetadata | None = self._frame(cam_id, stamp) if self.plays(cam_id) else None
            played.update(self._played(cam_id, frames, metadata.poses if metadata is not None else None))
            due = max(due, stamp + ((metadata.pose_latency or 0.0) if metadata is not None else 0.0))
        with self._waiting_lock:
            if played:
                self._last_due = max(self._last_due, due)
            self._waiting.append((self._last_due, played, timestamps))
        self._waker.set()

    def _played(self, cam_id: int, frames: FrameDict, recorded: PoseArrays | None) -> FrameDict:
        """A camera's poses with the recorded ones: nobody with an empty entry, NaN points where there is none."""
        if recorded is None:
            return {track_id: without_points(frame) for track_id, frame in frames.items()}
        if not recorded:
            return {}
        missed: int = sum(1 for track_id in frames if track_id not in recorded)
        if missed:
            with self._lock:
                warning: DropWarning = self.missed.setdefault(
                    cam_id, DropWarning('Recorded poses', f'cam {cam_id} poses without their track_id'))
            warning.add(missed)
        return {track_id: recorded_pose(frame, *recorded[track_id]) if track_id in recorded else without_points(frame)
                for track_id, frame in frames.items()}

    def _send(self) -> None:
        """This node's thread: each waiting set's poses out at their moment."""
        while True:
            with self._waiting_lock:
                if not self._running:
                    return
                due: float | None = self._waiting[0][0] if self._waiting else None
                frames: FrameDict | None = None
                timestamps: dict[int, float] = {}
                if due is not None and due <= time.perf_counter():
                    _, frames, timestamps = self._waiting.popleft()
            if frames is None:
                self._waker.wait(due)
                continue
            self._notify_pose_set_callbacks(frames, timestamps)
            with self._lock:
                warnings: list[DropWarning] = list(self.missed.values())
            if frames:
                stamp: float = max(frame.timestamp for frame in frames.values())
                for warning in warnings:
                    warning.warn(stamp)             # paced by the poses' capture time
