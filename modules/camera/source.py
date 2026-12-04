"""The camera contract: what an app and the pipeline see of a camera, whichever device fulfils it."""

from dataclasses import dataclass
from typing import Callable, Protocol, TypeAlias

import numpy as np

from .camera_status import CameraStatus
from .frame import CameraFrame, DepthAlignment, FrameReadings, FrameType, SourceFrame
from .tracklet import CameraMasks, CameraPoses, CameraTracklets

CameraFrameCallback: TypeAlias = Callable[[CameraFrame], None]
CameraTrackletCallback: TypeAlias = Callable[[CameraTracklets], None]
CameraPosesCallback: TypeAlias = Callable[[CameraPoses], None]
CameraMasksCallback: TypeAlias = Callable[[CameraMasks], None]


@dataclass(frozen=True)
class ClipFrame:
    """A recorded frame as the player hands it over: a DEPTH frame's `confidence` (None for a VIDEO frame and a
    recording without it), the `metadata` recorded with it, its `timestamp`, its capture on the play's clock, its
    `readings`, and the recorded frame it is; metadata, timestamp and readings are None for a recording without
    metadata."""
    cam_id: int
    kind: FrameType
    image: np.ndarray
    confidence: np.ndarray | None
    metadata: object
    timestamp: float | None
    readings: FrameReadings | None
    source_frame: SourceFrame


ClipFrameCallback: TypeAlias = Callable[[ClipFrame], None]


@dataclass(frozen=True)
class ClipInfo:
    """What a camera's recorded frames were as recorded, handed once before the first of them: whether the camera
    straightened them itself (None: not recorded), the first frame's readings (None: none recorded), their size and
    their 3x3 lens in px (None: not recorded), whether they are still to be mirrored left to right, and whether depth
    was recorded with them, with its alignment (None: on the video's view already)."""
    cam_id: int
    straightened: bool | None
    readings: FrameReadings | None
    size: tuple[int, int] | None
    intrinsics: list[list[float]] | None
    mirror: bool
    depth: bool = False
    depth_alignment: DepthAlignment | None = None


ClipInfoCallback: TypeAlias = Callable[[ClipInfo], None]


class ClipSource(Protocol):
    """Recorded frames for a camera to feed through its device: the recording's player."""

    def add_frame_callback(self, callback: ClipFrameCallback) -> None: ...
    def add_info_callback(self, callback: ClipInfoCallback) -> None: ...


class CameraSource(Protocol):
    """One camera: a thread that delivers frames and, when it runs a detector, tracklets; `cam_id` is its index in
    the app and on all it emits, `connected` whether its device is open now; `update` has its parts write their
    readings and verdicts at `now`, on the app's tick, and `status` hands what it says of itself then."""
    cam_id: int

    @property
    def connected(self) -> bool: ...

    def status(self) -> CameraStatus: ...

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def join(self, timeout: float | None = None) -> None: ...
    def update(self, now: float) -> None: ...
    def add_frame_callback(self, callback: CameraFrameCallback) -> None: ...
    def add_tracklet_callback(self, callback: CameraTrackletCallback) -> None: ...
