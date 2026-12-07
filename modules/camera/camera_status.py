"""A camera's status: its verdict, combined from the verdicts of its parts."""

import math
from dataclasses import dataclass, field
from typing import Protocol

from modules.utils import Verdict

from .imu_readout import ImuReadout
from .settings import SourceSettings
from .stream_meter import StreamMeter


@dataclass(frozen=True)
class CameraStatus:
    """What a camera says of itself, a part of the rig's light (`HealthPart`): its verdict, each part's by name, the
    reason it is off (the log's text, '' when it is not), its video's rate (/s), its IMU's signed (tilt, roll)
    deviation (°) from the correction, None while it has no reading, and its name."""
    health: Verdict = Verdict.RED
    parts: dict[str, Verdict] = field(default_factory=dict)
    reason: str = 'not running'
    fps: float = 0.0
    deviation: tuple[float, float] | None = None
    name: str = 'camera'


class HasCameraStatus(Protocol):
    """A camera asked what it says of itself."""
    def status(self) -> CameraStatus: ...


class CameraPart(Protocol):
    """A part of a camera, its readings' writer: its name, as the camera's status names it, its verdict and why it is
    off ('' when it is not)."""
    name: str
    health: Verdict
    reason: str


class CameraParts:
    """The parts a camera's backend built, each its own writer, and the camera's verdict from them: red not running,
    else the worst of its parts, gray counted as green; written as `health` into the camera's settings, and handed as
    its `status`, under the camera's `name`."""

    def __init__(self, settings: SourceSettings, video: StreamMeter, depth: StreamMeter | None = None,
                 imu: ImuReadout | None = None, device: CameraPart | None = None, name: str = 'camera') -> None:
        self.settings: SourceSettings = settings
        self.name: str = name
        self.video: StreamMeter = video
        self.imu: ImuReadout | None = imu
        self._parts: list[CameraPart] = [part for part in (device, video, depth, imu) if part is not None]
        self.status: CameraStatus = CameraStatus(name=name)

    def update(self, running: bool) -> None:
        """The camera's verdict, after its parts have judged."""
        parts: dict[str, Verdict] = {part.name: part.health for part in self._parts}
        if not running:
            verdict, reason = Verdict.RED, 'not running'
        else:
            verdict = max(Verdict.GREEN, *parts.values())
            reason = ', '.join(part.reason for part in self._parts if part.reason)
        imu: ImuReadout | None = self.imu
        deviation: tuple[float, float] | None = (imu.deviation if imu is not None and not math.isnan(imu.measured[0])
                                                 else None)
        self.settings.reason = reason
        self.settings.health = verdict
        self.status = CameraStatus(verdict, parts, reason, self.video.fps, deviation, self.name)
