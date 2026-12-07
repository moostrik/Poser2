"""PerceptionRoute: what low_flow's perception hands out, on the camera (`CameraPerception`) or on the PC
(`PcPerception`)."""

from collections.abc import Callable
from typing import Protocol

from modules.camera import StreamMeter, TrackletDictCallback
from modules.pose import FrameDictCallback
from modules.perception import PerceptionResult, PlayerGates, PoseSetCallback

ResultCallback = Callable[[PerceptionResult], None]


class PerceptionRoute(Protocol):
    """The players, the pose sets and the results the perception frame join waits for, from the uploader's images; the
    pose pipeline's frame source."""

    @property
    def streams(self) -> list[list[StreamMeter]]:
        """Its outputs' meters by camera, the perception light's parts."""
        ...

    @property
    def join_results(self) -> tuple[type[PerceptionResult], ...]:
        """The result types the perception frame join waits for."""
        ...

    @property
    def aspect_ratio(self) -> float:
        """The width over the height of the box its poses' points are counted in: its pose model's input."""
        ...

    @property
    def track_ids(self) -> list[int]:
        """The ids its poses can have: one slot per player."""
        ...

    def add_players_callback(self, callback: TrackletDictCallback[None]) -> None: ...
    def add_frames_callback(self, callback: FrameDictCallback) -> None: ...
    def add_pose_set_callback(self, callback: PoseSetCallback) -> None: ...
    def add_result_callback(self, callback: ResultCallback) -> None:
        """The results the perception frame join waits for, one of each type for every image."""
        ...

    def gates(self) -> PlayerGates:
        """The gates its players are picked by, as the perception monitor draws them."""
        ...

    def update(self, now: float) -> None:
        """The readout: each output's rate, latency and verdict at `now`, on the app's tick."""
        ...

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def wait_ready(self) -> None:
        """Wait until its models on the PC are set up; one that cannot load raises."""
        ...
