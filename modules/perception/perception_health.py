"""PerceptionHealth: perception's streams, the worst camera's of each, as one light."""

from collections.abc import Sequence
from dataclasses import dataclass

from modules.camera import StreamMeter
from modules.settings import BaseSettings, Field, Pinned, Widget
from modules.utils import HealthLight, Verdict


class PerceptionHealthSettings(BaseSettings):
    """The rig's one light on its perception."""
    reason:          Field[str]      = Field("", access=Field.DISPLAY, visible=False, description="Each camera's stream that is off, with its reason")
    health:          Field[Verdict]  = Field(Verdict.GREY, access=Field.DISPLAY, pinned=Pinned.MAIN, widget=Widget.status, reason=reason,
                                          label="perception", description="The worst stream's verdict; its group and the log say why")


@dataclass(frozen=True)
class _CameraStream:
    """One camera's meter of a stream, a part of the light named after its camera."""
    meter: StreamMeter
    cam_id: int

    @property
    def name(self) -> str:
        return f'camera {self.cam_id}'

    @property
    def health(self) -> Verdict:
        return self.meter.health

    @property
    def reason(self) -> str:
        return self.meter.reason


class PerceptionHealth:
    """The producers' streams combined into perception's one light (`HealthLight`): `streams` holds each producer's
    meters by camera, and each camera's meter of each stream is a part. Updated on the render tick after the
    producers' readouts, it reads each meter's verdict from the meter."""

    def __init__(self, streams: Sequence[Sequence[StreamMeter]], settings: PerceptionHealthSettings) -> None:
        self.settings: PerceptionHealthSettings = settings
        self._parts: list[_CameraStream] = [_CameraStream(meter, cam_id) for meters in streams
                                            for cam_id, meter in enumerate(meters)]
        self._light: HealthLight = HealthLight('Perception')

    def update(self, now: float) -> None:
        """The light from the streams' meters. Cheap; call it on the render tick, at its time `now` (s)."""
        self._light.update(now, self._parts)
        self.settings.reason = self._light.reason
        self.settings.health = self._light.health
