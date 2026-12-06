"""The pose set: an image set's poses with the capture times of its images, by camera, an empty set's included; None
for a set its model did not run on."""

from typing import Callable, TypeAlias

from modules.pose import FrameDict
from modules.utils import Broadcast

PoseSetCallback: TypeAlias = Callable[[FrameDict | None, dict[int, float]], None]     # the poses (None: not run), each camera's capture time


class PoseSetCallbackMixin:
    """The pose set callbacks of a producer of poses."""

    def __init__(self) -> None:
        self._pose_set_callbacks: Broadcast[[FrameDict | None, dict[int, float]]] = Broadcast(name='pose set')

    def _notify_pose_set_callbacks(self, poses: FrameDict | None, timestamps: dict[int, float]) -> None:
        self._pose_set_callbacks(poses, timestamps)

    def add_pose_set_callback(self, callback: PoseSetCallback) -> None:
        """Each image set's poses with its capture times by camera, an empty set included, None where its model did not
        run."""
        self._pose_set_callbacks.add_callback(callback)
