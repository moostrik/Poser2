"""PerceptionRoute: what hd_trio's perception hands out, from the PC's models (`PcPerception`) or from a recording
(`RecordedPerception`)."""

from collections.abc import Callable
from typing import Protocol

from modules.camera import CameraTrackletCallback, StreamMeter, TrackletDictCallback
from modules.pose import FrameDictCallback
from modules.perception import Masks, PerceptionResult, PoseSetCallback

ResultCallback = Callable[[PerceptionResult], None]
MasksCallback = Callable[[Masks], None]


class PerceptionRoute(Protocol):
    """The players, the cameras' tracklets, the pose sets, the masks and the results the perception frame join waits
    for; the pose pipeline's frame source."""

    @property
    def streams(self) -> list[list[StreamMeter]]:
        """Its models' meters by camera, the perception light's parts; none from a recording."""
        ...

    @property
    def join_results(self) -> tuple[type[PerceptionResult], ...]:
        """The result types the perception frame join waits for."""
        ...

    @property
    def track_ids(self) -> list[int]:
        """The ids its poses can have: one slot per player."""
        ...

    def add_players_callback(self, callback: TrackletDictCallback[None]) -> None: ...
    def add_camera_tracklets_callback(self, callback: CameraTrackletCallback) -> None:
        """Each camera's tracklets in the straight image, as the perception monitor shows them."""
        ...

    def add_cam_tracklets_callback(self, callback: CameraTrackletCallback) -> None:
        """Each camera's tracklets named with their players, as a camera that picks its players records them."""
        ...

    def add_frames_callback(self, callback: FrameDictCallback) -> None: ...
    def add_pose_set_callback(self, callback: PoseSetCallback) -> None: ...
    def add_result_callback(self, callback: ResultCallback) -> None:
        """The results besides the poses that the perception frame join waits for, one of each type for every image."""
        ...

    def add_masks_callback(self, callback: MasksCallback) -> None:
        """Each camera's masks, as the recorder keeps them."""
        ...

    def update(self, now: float) -> None:
        """The readout: each model's rate, latency and verdict at `now`, on the app's tick."""
        ...

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def wait_ready(self) -> None:
        """Wait until its models are set up; one that cannot load raises."""
        ...
