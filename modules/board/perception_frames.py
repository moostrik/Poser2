from __future__ import annotations

from collections import deque
from threading import Lock
from typing import Protocol, TYPE_CHECKING

from modules.utils import DropWarning

if TYPE_CHECKING:
    from modules.perception import PerceptionFrame

KEPT: int = 4       # frames a camera keeps for the render's next tick; beyond that the oldest is dropped and counted


class HasPerceptionFrames(Protocol):
    """Each camera's frames since the render took them last: color, depth and poses of one moment, keyed by cam_id."""
    def take_perception_frames(self, cam_id: int) -> list[PerceptionFrame]: ...
    def set_perception_frame(self, frame: PerceptionFrame) -> None: ...


class PerceptionFrameStoreMixin:
    """Thread-safe frame storage: each camera's frames in the order they came, until the render takes them.
    A reader takes what is there and never waits for it. Beyond `KEPT` waiting the oldest is dropped and counted."""

    def __init__(self) -> None:
        self._perception_frame_lock = Lock()
        self._perception_frames: dict[int, deque[PerceptionFrame]] = {}
        self._perception_frames_warning: DropWarning = DropWarning('Board perception frames')

    def take_perception_frames(self, cam_id: int) -> list[PerceptionFrame]:
        """The camera's frames since the last take, oldest first."""
        with self._perception_frame_lock:
            waiting: deque[PerceptionFrame] | None = self._perception_frames.get(cam_id)
            if not waiting:
                return []
            frames: list[PerceptionFrame] = list(waiting)
            waiting.clear()
            return frames

    def set_perception_frame(self, frame: PerceptionFrame) -> None:
        with self._perception_frame_lock:
            waiting: deque[PerceptionFrame] = self._perception_frames.setdefault(frame.cam_id, deque())
            if len(waiting) >= KEPT:
                waiting.popleft()
                self._perception_frames_warning.add()
            waiting.append(frame)
        self._perception_frames_warning.warn(frame.timestamp)        # paced by the frames' capture time
