"""The camera contract: what an app and the pipeline see of a camera, whichever device fulfils it."""

from typing import Callable, Protocol, TypeAlias

from modules.recording import CaptureCallback

from .camera_status import CameraStatus
from .frame import CameraFrame
from .masks import CameraMasks
from .pose import CameraPoses
from .tracklet import CameraTracklets

CameraFrameCallback: TypeAlias = Callable[[CameraFrame], None]
CameraTrackletCallback: TypeAlias = Callable[[CameraTracklets], None]
CameraPosesCallback: TypeAlias = Callable[[CameraPoses], None]
CameraMasksCallback: TypeAlias = Callable[[CameraMasks], None]


class ClipSource(Protocol):
    """Recorded captures for a camera to feed through its device: the recording's player. Its info callback has each
    camera's first capture before it goes out."""

    def add_capture_callback(self, callback: CaptureCallback) -> None: ...
    def add_info_callback(self, callback: CaptureCallback) -> None: ...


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
