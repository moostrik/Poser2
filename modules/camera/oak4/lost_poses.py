"""The frames whose poses were lost on the way: each frame's capture time, noted until a poses message of it or of a
later frame comes."""

from collections import deque
from threading import Lock

import numpy as np

from modules.pose import NUM_KEYPOINTS

from .. import CameraPose

NOTED: int = 64         # frames noted: past it the oldest is forgotten, as when the poses stop while the frames go on


class LostPoses:
    """Notes each frame's capture time (`note`), on one thread, and says at each poses message, on another, the frames
    before it whose poses never came, each with the players of the message before, missing: NaN points and no box
    (`before`)."""

    def __init__(self) -> None:
        self._lock: Lock = Lock()
        self._noted: deque[float] = deque(maxlen=NOTED)
        self._players: list[int] | None = None      # the last message's; None before the first
        self._last: float = float('-inf')           # its frame's capture

    def note(self, timestamp: float) -> None:
        """A frame captured at `timestamp` was handed over."""
        with self._lock:
            if timestamp > self._last:              # a frame that comes after its poses is not lost
                self._noted.append(timestamp)

    def before(self, timestamp: float, poses: list[CameraPose]) -> list[tuple[float, list[CameraPose]]]:
        """The frames noted before the one captured at `timestamp`, whose poses came now, oldest first; none before the
        first message."""
        with self._lock:
            lost: list[float] = []
            while self._noted and self._noted[0] <= timestamp:
                noted: float = self._noted.popleft()
                if noted < timestamp:
                    lost.append(noted)
            players, self._players = self._players, [pose.track_id for pose in poses]
            self._last = timestamp
        if players is None:
            return []
        return [(each, [CameraPose(track_id, np.full((NUM_KEYPOINTS, 3), (np.nan, np.nan, 0.0), np.float32), None)
                        for track_id in players]) for each in lost]

    def clear(self) -> None:
        """Empties it for a new pipeline."""
        with self._lock:
            self._noted.clear()
            self._players = None
            self._last = float('-inf')
