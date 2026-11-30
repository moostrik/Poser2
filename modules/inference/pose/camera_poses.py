"""CameraPoses: a join, the crop step's poses and the camera's keypoints of one capture, brought together as the poses the
camera's own pose model makes (INFERENCE.md, *The camera's poses*).

It takes the crop step's poses with their crops (`submit`, a `crop.SetCallback`), each pose's box the window cut at its
image's capture, and the uploader's straightened tracklets (`submit_cam_tracklets`), kept per camera by capture time. A
pose goes on with the keypoints of its slot's tracklet of its own capture, a lost one's too, normalized to its box; with
NaN points where there are none: no box, no tracklet, or one without keypoints. A recording's tracklets name no slot: a pose that
was cut takes its device id's, by the tracker's players (`set_tracklets`) when it is submitted, as the device reuses its
ids.

A set goes on whole, in the order it came, once each of its cameras has its message or a later one, which says it never
comes. An empty set goes on in its place. Past `WAITING` sets the oldest goes on with the points that came, counted in
`dropped`. The submits queue for the join's own thread (`utils.Stage`), which does the rest.
"""

from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from threading import Lock

import numpy as np

from modules.camera import CameraTracklet, CameraTracklets
from modules.pose import BBox, Frame, FrameDict, Points2D, replace
from modules.settings import BaseSettings, Field
from modules.tracker import TrackerAnnotation, Tracklet
from modules.utils import CaptureStream, DropWarning, Rect, Stage

from ..preprocessing import crop
from .missing_points import without_points
from .pose_set import PoseSetCallbackMixin

WAITING: int = 16       # sets waiting for their cameras' messages
KEPT: int = 32          # messages kept per camera: they come around their image's crops, a few frames apart


class CameraPosesSettings(BaseSettings):
    """The camera's poses' monitor."""
    dropped: Field[int] = Field(0, access=Field.READ, description="Pose sets handed on before their camera's keypoints came")


@dataclass(frozen=True)
class _PoseSet:
    """The crop step's poses of one process, its capture times by camera, and the device id of each pose that was cut."""
    poses: FrameDict
    timestamps: dict[int, float]
    device_ids: dict[int, int]

    @property
    def stamps(self) -> dict[int, float]:
        """The capture of each camera with a pose in the set."""
        return {pose.cam_id: pose.timestamp for pose in self.poses.values()}


class CameraPoses(PoseSetCallbackMixin):
    """See the module docstring."""

    def __init__(self, settings: CameraPosesSettings) -> None:
        super().__init__()
        self.settings: CameraPosesSettings = settings
        self._lock: Lock = Lock()
        self._players: dict[int, int] = {}      # each player's device id by track_id, under the lock
        # On the join's thread: each camera's messages by capture time, and the sets waiting, oldest first
        self._messages: dict[int, CaptureStream[CameraTracklets]] = defaultdict(lambda: CaptureStream(KEPT))
        self._sets: deque[_PoseSet] = deque()
        self._drop_warning: DropWarning = DropWarning('CameraPoses')
        self._stage: Stage[_PoseSet | CameraTracklets] = Stage('CameraPoses', job=self._take, size=None)

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()

    def settle(self) -> None:
        """Return once every item submitted before is taken."""
        self._stage.settle()

    # ── Inputs ─────────────────────────────────────────────────────────

    def set_tracklets(self, tracklet_dict: Mapping[int, Tracklet[TrackerAnnotation | None]]) -> None:
        """The tracker's players, by track_id (its tracklet callback)."""
        with self._lock:
            self._players = {track_id: tracklet.device_id for track_id, tracklet in tracklet_dict.items()}

    def submit(self, poses: FrameDict, crops: crop.CropImageDict, timestamps: dict[int, float]) -> None:
        """The crop step's poses with their crops and capture times (a `crop.SetCallback`)."""
        with self._lock:
            players: dict[int, int] = self._players
        cut: list[int] = [track_id for track_id in poses if track_id in crops and crops[track_id].crop is not None]
        self._stage.submit(_PoseSet(poses, timestamps, {track_id: players[track_id] for track_id in cut if track_id in players}))

    def submit_cam_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The uploader's straightened tracklets (its tracklet callback)."""
        self._stage.submit(cam_tracklets)

    # ── The join's thread ──────────────────────────────────────────────

    def _take(self, item: _PoseSet | CameraTracklets) -> None:
        if isinstance(item, CameraTracklets):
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
        self._notify_pose_set_callbacks({track_id: self._with_points(pose, waiting.device_ids.get(track_id))
                                         for track_id, pose in waiting.poses.items()}, waiting.timestamps)
        if waiting.poses:
            self._drop_warning.warn(max(waiting.stamps.values()))       # paced by the poses' capture time

    def _with_points(self, pose: Frame, device_id: int | None) -> Frame:
        """The pose with the keypoints its camera found for its slot, or without slots its device id, in its own capture;
        NaN points without."""
        message: CameraTracklets | None = self._messages[pose.cam_id].at(pose.timestamp)
        tracklets: list[CameraTracklet] = message.tracklets if message is not None else []
        keypoints: np.ndarray | None = next(
            (tracklet.keypoints for tracklet in tracklets
             if (tracklet.id == device_id if tracklet.track_id is None else tracklet.track_id == pose.track_id)), None)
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
