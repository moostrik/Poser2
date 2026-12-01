"""CameraPoseProducer: the producer of the poses a camera makes itself (PERCEPTION.md, *The camera's poses*): each poses
message (`submit`, a camera's poses callback), live, fed or replayed, becomes a pose set, each pose with its crop's box
and its points in it; a pose without a box goes on with NaN points. The submits queue for its own thread (`utils.Stage`), which
does it. A message that fails goes on with its players without points.
"""

import numpy as np

from modules.camera import CameraPose, CameraPoses
from modules.pose import BBox, Frame, FrameDict, FrameDictCallback, Points2D
from modules.utils import Broadcast, Rect, Stage

from .pose_set import PoseSetCallbackMixin


class CameraPoseProducer(PoseSetCallbackMixin):
    """See the module docstring."""

    def __init__(self, max_players: int) -> None:
        super().__init__()
        self._max_players: int = max_players
        self._frames_callbacks: Broadcast[[FrameDict]] = Broadcast(name='camera poses')
        self._stage: Stage[CameraPoses] = Stage('CameraPoseProducer', job=self._run, drop=self._dropped, size=None)

    @property
    def track_ids(self) -> list[int]:
        """The ids it can emit: one slot per player."""
        return list(range(self._max_players))

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()

    def settle(self) -> None:
        """Return once every message submitted before is handed on."""
        self._stage.settle()

    def add_frames_callback(self, callback: FrameDictCallback) -> None:
        """The poses, from its thread, before the pose set callbacks."""
        self._frames_callbacks.add_callback(callback)

    def submit(self, cam_poses: CameraPoses) -> None:
        """A camera's poses of a frame (its poses callback)."""
        self._stage.submit(cam_poses)

    def _run(self, message: CameraPoses) -> None:
        self._hand_on(message, {pose.track_id: _frame(message, pose) for pose in message.poses})

    def _dropped(self, message: CameraPoses) -> None:
        """A message that failed: its players without box and points, in its place."""
        self._hand_on(message, {pose.track_id: Frame(pose.track_id, message.cam_id, message.timestamp) for pose in message.poses})

    def _hand_on(self, message: CameraPoses, poses: FrameDict) -> None:
        self._frames_callbacks(poses)
        self._notify_pose_set_callbacks(poses, {message.cam_id: message.timestamp})


def _frame(message: CameraPoses, pose: CameraPose) -> Frame:
    features: dict = {}
    if pose.box is not None:
        features = {BBox: BBox.from_rect(pose.box), Points2D: points_in_box(pose.keypoints, pose.box)}
    return Frame(pose.track_id, message.cam_id, message.timestamp, features)


def points_in_box(keypoints: np.ndarray, box: Rect) -> Points2D:
    """Keypoints (17, 3) normalized to the image, as the points of a pose whose box is `box`; one that is nowhere in
    the image (not finite) is NaN, score 0.0."""
    found: np.ndarray = np.isfinite(keypoints).all(axis=1)
    x: np.ndarray = np.where(found, (keypoints[:, 0] - box.x) / box.width, np.nan)
    y: np.ndarray = np.where(found, (keypoints[:, 1] - box.y) / box.height, np.nan)
    return Points2D.from_xy_arrays(x, y, np.where(found, keypoints[:, 2], 0.0).astype(np.float32))
