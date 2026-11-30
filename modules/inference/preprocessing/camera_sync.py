"""The cameras' sync: the cameras' messages of one moment, one per camera, as a set.

The cameras run at one frame rate, so each keeps its phase, its place in the frame cycle (its capture time modulo
`1 / fps`, averaged over `PHASE_FRAMES` frames). The rounds are cut in the middle of the largest gap between the
phases of the live cameras (those with a message within `LIVE_FRAMES` frames). A set closes as soon as every live camera is in it, or when a message of a later round, or a
camera's second message, comes; a camera that did not come is then left out. Every message is in one set.

`submit` only queues a message, on the thread it comes on, for the sync's own thread (`utils.Stage`), at most
`WAITING` per camera; beyond that the oldest is dropped, counted in `dropped`, and still
takes its part in its round, which closes as it would have, without that camera. The thread decides the sets in the
order the messages came and hands each, by `cam_id`, to the set callbacks. A submit before `start` is an error; one
after `stop` is let go."""

import logging
import math
import time
from typing import Callable, Generic, TypeVar

from modules.camera import CameraFrame, CameraTracklets, FrameType
from modules.settings import BaseSettings, Field
from modules.utils import Broadcast, PerformanceTimer, Stage

logger = logging.getLogger(__name__)

WAITING: int = 16       # messages per camera waiting for the sync's thread
PHASE_FRAMES: int = 10  # frames a camera's phase is averaged over
LIVE_FRAMES: int = 2    # a camera without a message for this many frames is left out of the sets

SyncMessage = CameraFrame | CameraTracklets
M = TypeVar('M', CameraFrame, CameraTracklets)   # the message one sync pairs
SyncSetCallback = Callable[[dict[int, M]], None]


class CameraSyncSettings(BaseSettings):
    fps:     Field[float] = Field(30.0, access=Field.INIT, visible=False)
    dropped: Field[int]   = Field(0, access=Field.READ, description="Messages dropped: the sync fell behind, or failed")


class CameraSync(Generic[M]):
    """The cameras' sync, see the module docstring. Frames and tracklet messages are two separate instances with the
    same rule (`frame_sync`, `tracklet_sync`)."""

    def __init__(self, settings: CameraSyncSettings, stream_name: str = '') -> None:
        self.settings: CameraSyncSettings = settings
        self.name: str = f'CameraSync {stream_name}'.strip()
        self.stream_name: str = stream_name
        self._period: float = 1.0 / settings.fps

        # On the deciding thread
        self._phases: dict[int, tuple[float, float]] = {}  # each camera's phase, as an averaged unit vector
        self._newest: dict[int, float] = {}                 # each camera's newest capture time
        self._open: dict[int, M] = {}                       # the set being filled
        self._missed: set[int] = set()                      # the cameras whose message of the open round was dropped
        self._open_round: int | None = None

        self._callbacks: Broadcast[[dict[int, M]]] = Broadcast(name=self.name)
        self._wait: PerformanceTimer = PerformanceTimer(name=f"Wait camera sync {stream_name}".strip())
        self._stage: Stage[tuple[M, float]] = Stage(self.name, job=self._run, drop=self._dropped,
                                                    key=lambda item: item[0].cam_id, size=WAITING,
                                                    on_dropped=self._count_dropped)

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        """The thread ends; the messages still waiting are let go and logged."""
        self._stage.stop()

    def _run(self, item: tuple[M, float]) -> None:
        message, queued = item
        self._wait.add_time((time.perf_counter() - queued) * 1000.0, report=False)
        self._decide(message)

    def _count_dropped(self, total: int) -> None:
        self.settings.dropped = total

    def _dropped(self, item: tuple[M, float]) -> None:
        self._decide(item[0], dropped=True)

    # ── Inputs: each queues and returns ───────────────────────────────

    def submit(self, message: M) -> None:
        """A camera's frame or tracklet callback: the message, queued for the thread, the camera's oldest dropped beyond
        `WAITING`. Of the frames only VIDEO counts: a sync is one frame per camera."""
        if isinstance(message, CameraFrame) and message.kind != FrameType.VIDEO:
            return
        self._stage.submit((message, time.perf_counter()))

    def _decide(self, message: M, dropped: bool = False) -> None:
        """The message into its round's set; the set goes out once complete, or once a later round has begun. A
        dropped message takes its part in the rounds and is left out of its set."""
        cam_id: int = message.cam_id
        timestamp: float = message.timestamp
        period: float = self._period
        angle: float = 2.0 * math.pi * (timestamp % period) / period
        x, y = self._phases.get(cam_id, (math.cos(angle), math.sin(angle)))
        self._phases[cam_id] = (x + (math.cos(angle) - x) / PHASE_FRAMES, y + (math.sin(angle) - y) / PHASE_FRAMES)
        self._newest[cam_id] = timestamp
        live: set[int] = {cam for cam, newest in self._newest.items() if timestamp - newest <= LIVE_FRAMES * period}

        # The round of the camera's own frame cycle the message is nearest to, so its jitter never moves it across the cut
        x, y = self._phases[cam_id]
        phase: float = (math.atan2(y, x) % (2.0 * math.pi)) / (2.0 * math.pi) * period
        expected: float = phase + round((timestamp - phase) / period) * period
        round_index: int = math.floor((expected - self._cut(live)) / period)
        if self._open_round is not None and (round_index > self._open_round or cam_id in self._open or cam_id in self._missed):
            self._close()
        if self._open_round is None:
            self._open_round = round_index
        if dropped:
            self._missed.add(cam_id)
        else:
            self._open[cam_id] = message
        if live <= self._open.keys() | self._missed:
            self._close()

    def _cut(self, live: set[int]) -> float:
        """Where the rounds are cut in the frame cycle (s): the middle of the largest gap between the live cameras'
        phases."""
        period: float = self._period
        phases: list[float] = sorted((math.atan2(self._phases[cam][1], self._phases[cam][0]) % (2.0 * math.pi))
                                     / (2.0 * math.pi) * period for cam in live)
        width, start = max(((phases[(i + 1) % len(phases)] - phase) % period or period, phase)
                           for i, phase in enumerate(phases))
        return (start + width / 2.0) % period

    def _close(self) -> None:
        items: dict[int, M] = self._open
        self._open = {}
        self._missed = set()
        self._open_round = None
        if items:
            self._notify_callbacks(items)

    def add_set_callback(self, callback: SyncSetCallback[M]) -> None:
        """Every set, one message per camera by `cam_id`, on the deciding thread."""
        self._callbacks.add_callback(callback)

    def _notify_callbacks(self, items: dict[int, M]) -> None:
        self._callbacks(dict(items))
