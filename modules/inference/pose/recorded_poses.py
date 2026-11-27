"""The host's poses recorded with the video, played back in place of the pose model. The recorder packs them
(`frame_poses` in `modules/recording/recording_join.py`).

`RecordedPoses` is the inference stage's pose output in -sim, between the crop step and the pose model: it takes the
crop step's poses with their crops (`submit`, an `ImageCallback`) and emits the poses. It hears the player's frames
(`set_clip_frame`, a `ClipFrameCallback`) and keeps each frame's recorded poses by its capture on the play's clock, the
stamp the crops give the stage's poses. With the pose model off (`pose.enabled`) and while a camera's frames play the
poses track (`PoseTrackFeed.plays`), it sets each cropped pose's box and points from the recording by track_id: a
model that is on wins over the recording. It is a player: its own
thread makes each frame's poses at the moment the recorded latency gives it, and calls the callbacks itself; a frame
the recording has no poses for sends none, and a pose it has no track_id for goes on without points, counted.
Otherwise the crops go to the pose model, as live.
"""

import heapq
import logging
import time
from collections import defaultdict
from threading import Lock, Thread
import numpy as np

from typing import Protocol

from modules.camera import ClipFrame, FrameType
from modules.recording import FrameMetadata, PoseArrays, Track
from modules.pose import BBox, Frame, FrameDict, FrameDictCallbackMixin, Points2D, replace
from modules.utils import CaptureStream, DropWarning, Rect, Waker

from ..preprocessing import crop
from .pose_estimator import PoseEstimator

logger = logging.getLogger(__name__)

KEPT: int = 32          # recorded frames kept per camera: the stage asks for a frame's poses a few frames after it came


class PoseTrackFeed(Protocol):
    """What the recorded poses need of a player: whether a camera's frames play a track (`modules.recording.Player`)."""
    def plays(self, cam_id: int, track: Track) -> bool: ...


def recorded_pose(frame: Frame, box: np.ndarray, points: np.ndarray) -> Frame:
    """`frame` with the recorded box and points in place of its own."""
    return replace(frame, {BBox: BBox.from_rect(Rect(*(float(v) for v in box))),
                           Points2D: Points2D(values=points[:, :2].copy(), scores=points[:, 2].copy())})


class RecordedPoses(FrameDictCallbackMixin):
    """See the module docstring."""

    def __init__(self, feed: PoseTrackFeed, pose_estimator: PoseEstimator) -> None:
        super().__init__()
        self._feed: PoseTrackFeed = feed
        self._pose: PoseEstimator = pose_estimator
        self._pose.add_frames_callback(self._on_model)
        self._lock: Lock = Lock()
        self._recorded: dict[int, CaptureStream[FrameMetadata]] = defaultdict(lambda: CaptureStream(KEPT))
        self.missed: dict[int, DropWarning] = {}       # per camera, the poses whose track_id the recording has not
        # The poses waiting for their moment: (due, order, poses), on this node's thread
        self._waiting: list[tuple[float, int, FrameDict]] = []
        self._order: int = 0
        self._waiting_lock: Lock = Lock()
        self._waker: Waker = Waker()
        self._running: bool = False
        self._thread: Thread | None = None

    def start(self) -> None:
        self._pose.start()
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
        self._pose.stop()

    def reset(self) -> None:
        with self._waiting_lock:
            self._waiting.clear()

    # ── The player's frames ────────────────────────────────────────────

    def set_clip_frame(self, clip: ClipFrame) -> None:
        """A `ClipFrameCallback`, on the player's thread: the frame's recorded poses kept by its capture on the
        play's clock."""
        if clip.kind != FrameType.VIDEO or not isinstance(clip.metadata, FrameMetadata) or clip.timestamp is None:
            return
        with self._lock:
            self._recorded[clip.cam_id].add(clip.timestamp, clip.metadata)

    def clear_waiting(self) -> None:
        """The player's jump callback (a loop, a seek): the poses still waiting, and the frames kept, belong to
        the frames before it, and are dropped."""
        with self._lock:
            for recorded in self._recorded.values():
                recorded.clear()
        with self._waiting_lock:
            self._waiting.clear()

    # ── The crop step's poses ─────────────────────────────────────────

    def submit(self, cropped: FrameDict, crops: crop.CropImageDict) -> None:
        """The crop step's poses with their crops: a camera whose recorded poses play (`plays`), its recorded poses in
        place of the pose model's; the others' crops to the pose model, as live."""
        by_cam: dict[int, FrameDict] = defaultdict(dict)
        for track_id, frame in cropped.items():
            by_cam[frame.cam_id][track_id] = frame
        modelled: FrameDict = {}
        for cam_id, cam_frames in by_cam.items():
            if self.plays(cam_id):
                self._play(cam_id, cam_frames)
            else:
                modelled.update(cam_frames)
        if modelled or not cropped:
            self._pose.submit(modelled, {track_id: crops[track_id] for track_id in modelled if track_id in crops})

    def plays(self, cam_id: int) -> bool:
        """Whether a camera's poses are the recording's: the pose model is off, and its frames play the poses track."""
        return not self._pose.settings.enabled and self._feed.plays(cam_id, Track.POSES)

    def _play(self, cam_id: int, frames: FrameDict) -> None:
        stamp: float = max(frame.timestamp for frame in frames.values())     # the image's capture, the crops' stamp
        with self._lock:
            metadata: FrameMetadata | None = self._recorded[cam_id].at(stamp)
        if metadata is None or metadata.poses is None:
            return
        recorded: PoseArrays = metadata.poses
        played: FrameDict = {}
        missed: int = 0
        for track_id, frame in frames.items():
            if track_id in recorded:
                played[track_id] = recorded_pose(frame, *recorded[track_id])
            else:
                played[track_id] = frame
                missed += 1
        if missed:
            with self._lock:
                warning: DropWarning = self.missed.setdefault(
                    cam_id, DropWarning(f'Recorded poses: cam {cam_id} poses without their track_id'))
            warning.add(missed)
        due: float = stamp + (metadata.pose_latency or 0.0)
        with self._waiting_lock:
            heapq.heappush(self._waiting, (due, self._order, played))
            self._order += 1
        self._waker.set()

    def _send(self) -> None:
        """This node's thread: each waiting frame's poses out at their moment."""
        while True:
            with self._waiting_lock:
                if not self._running:
                    return
                due: float | None = self._waiting[0][0] if self._waiting else None
                frames: FrameDict | None = None
                if due is not None and due <= time.perf_counter():
                    _, _, frames = heapq.heappop(self._waiting)
            if frames is None:
                self._waker.wait(due)
                continue
            self._notify_frames_callbacks(frames)
            assert due is not None
            with self._lock:
                warnings: list[DropWarning] = list(self.missed.values())
            for warning in warnings:
                warning.warn(due)               # the frame's moment, on this loop's clock

    def _on_model(self, frames: FrameDict) -> None:
        """The pose model's poses, of the cameras whose recorded poses do not play: on to the stage."""
        self._notify_frames_callbacks(frames)
