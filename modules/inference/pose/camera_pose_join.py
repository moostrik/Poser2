"""CameraPoseJoin: a join, the crop step's poses and the camera's poses of one capture, brought together as the poses the
camera's own pose model makes (INFERENCE.md, *The camera's poses*).

It takes the crop step's poses with their crops (`submit`, a `crop.SetCallback`), each pose's box the window cut at its
image's capture, the camera's poses, a message a frame (`submit_cam_poses`), kept per camera by capture time, and the
camera's frames (`note_frame`), which say how the points not marked straight are straightened as their image is. A pose
goes on with the points of its slot in its own capture, normalized to its box; with NaN points where there are none: no
box, no message, none of its slot in it, or, counted in `dropped`, no frame of its camera yet to straighten it by.

A set goes on whole, in the order it came, once each of its cameras has its message or a later one, which says it never
comes. An empty set goes on in its place. Past `WAITING` sets the oldest goes on with the points that came, counted in
`dropped`. The submits queue for the join's own thread (`utils.Stage`), which does the rest.
"""

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from modules.camera import CameraFrame, CameraPoses, FrameType
from modules.pose import BBox, Frame, FrameDict, Points2D, replace
from modules.settings import BaseSettings, Field
from modules.utils import CaptureStream, DropWarning, Rect, Stage

from ..preprocessing import TrackletStraightening, crop
from .missing_points import without_points
from .pose_set import PoseSetCallbackMixin

WAITING: int = 16       # sets waiting for their cameras' messages
KEPT: int = 32          # messages kept per camera: they come around their image's crops, a few frames apart


class CameraPoseJoinSettings(BaseSettings):
    """The join's monitor."""
    dropped: Field[int] = Field(0, access=Field.READ, description="Pose sets handed on before their camera's poses or its first frame came")


@dataclass(frozen=True)
class _PoseSet:
    """The crop step's poses of one process, and its capture times by camera."""
    poses: FrameDict
    timestamps: dict[int, float]

    @property
    def stamps(self) -> dict[int, float]:
        """The capture of each camera with a pose in the set."""
        return {pose.cam_id: pose.timestamp for pose in self.poses.values()}


class CameraPoseJoin(PoseSetCallbackMixin):
    """See the module docstring."""

    def __init__(self, settings: CameraPoseJoinSettings) -> None:
        super().__init__()
        self.settings: CameraPoseJoinSettings = settings
        self._straightening: TrackletStraightening = TrackletStraightening()
        # On the join's thread: each camera's messages by capture time, and the sets waiting, oldest first
        self._messages: dict[int, CaptureStream[CameraPoses]] = defaultdict(lambda: CaptureStream(KEPT))
        self._sets: deque[_PoseSet] = deque()
        self._drop_warning: DropWarning = DropWarning('CameraPoseJoin')
        self._stage: Stage[_PoseSet | CameraPoses] = Stage('CameraPoseJoin', job=self._take, size=None)

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()

    def settle(self) -> None:
        """Return once every item submitted before is taken."""
        self._stage.settle()

    # ── Inputs ─────────────────────────────────────────────────────────

    def note_frame(self, frame: CameraFrame) -> None:
        """A camera frame callback, before the uploader's: how the frame is straightened."""
        if frame.kind == FrameType.VIDEO:
            self._straightening.note(frame)

    def submit(self, poses: FrameDict, crops: crop.CropImageDict, timestamps: dict[int, float]) -> None:
        """The crop step's poses with their crops and capture times (a `crop.SetCallback`)."""
        self._stage.submit(_PoseSet(poses, timestamps))

    def submit_cam_poses(self, cam_poses: CameraPoses) -> None:
        """The camera's poses of a frame (its poses callback)."""
        self._stage.submit(cam_poses)

    # ── The join's thread ──────────────────────────────────────────────

    def _take(self, item: _PoseSet | CameraPoses) -> None:
        if isinstance(item, CameraPoses):
            self._messages[item.cam_id].add(item.timestamp, item)
        else:
            self._sets.append(item)
        while self._sets and (self._ready(self._sets[0]) or len(self._sets) > WAITING):
            self._hand_on(self._sets.popleft())

    def _ready(self, poses: _PoseSet) -> bool:
        """Whether each camera of the set has its message, or a later one."""
        return all(self._messages[cam_id].keeps_up(timestamp) for cam_id, timestamp in poses.stamps.items())

    def _hand_on(self, waiting: _PoseSet) -> None:
        if not self._ready(waiting):
            self.settings.dropped += 1
            self._drop_warning.add()
        points: dict[int, np.ndarray] = {}      # by slot, in the image; a slot is one camera's
        for cam_id, timestamp in waiting.stamps.items():
            message: CameraPoses | None = self._messages[cam_id].at(timestamp)
            if message is None:
                continue
            straight: CameraPoses | None = self._straightening.straightened(message)
            if straight is None:                # its camera has no frames yet: no points
                self.settings.dropped += 1
                self._drop_warning.add()
                continue
            points.update((pose.track_id, pose.keypoints) for pose in straight.poses)
        self._notify_pose_set_callbacks({track_id: _with_points(pose, points.get(track_id))
                                         for track_id, pose in waiting.poses.items()}, waiting.timestamps)
        if waiting.poses:
            self._drop_warning.warn(max(waiting.stamps.values()))       # paced by the poses' capture time


def _with_points(pose: Frame, keypoints: np.ndarray | None) -> Frame:
    """The pose with the points its camera found of its slot in its own capture; NaN points without."""
    if keypoints is None or pose[BBox].valid_count < len(BBox.enum()):
        return without_points(pose)
    return replace(pose, {Points2D: points_in_box(keypoints, pose[BBox].to_rect())})


def points_in_box(keypoints: np.ndarray, box: Rect) -> Points2D:
    """Keypoints (17, 3) normalized to the image, as the points of a pose whose box is `box`; one that is nowhere in
    the image (not finite) is NaN, score 0.0."""
    found: np.ndarray = np.isfinite(keypoints).all(axis=1)
    x: np.ndarray = np.where(found, (keypoints[:, 0] - box.x) / box.width, np.nan)
    y: np.ndarray = np.where(found, (keypoints[:, 1] - box.y) / box.height, np.nan)
    return Points2D.from_xy_arrays(x, y, np.where(found, keypoints[:, 2], 0.0).astype(np.float32))
