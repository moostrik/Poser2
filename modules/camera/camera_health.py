"""The rig's camera health: the worst camera's verdict, as one light."""

from collections.abc import Sequence

from modules.settings import BaseSettings, Field, Pinned, Widget
from modules.utils import HealthLight, Verdict

from .camera_status import HasCameraStatus


class CameraHealthSettings(BaseSettings):
    """The rig's one light on its cameras."""
    reason:          Field[str]      = Field("", access=Field.DISPLAY, visible=False, description="Each camera that is off, with its reason")
    health:          Field[Verdict]  = Field(Verdict.GREY, access=Field.DISPLAY, pinned=Pinned.MAIN, widget=Widget.status, reason=reason,
                                          label="camera", description="The worst camera's verdict; its group and the log say why")


class CameraHealth:
    """The cameras' statuses combined into the rig's one light (`HealthLight`), each camera a part."""

    def __init__(self, sources: Sequence[HasCameraStatus], settings: CameraHealthSettings) -> None:
        self._sources: Sequence[HasCameraStatus] = sources
        self.settings: CameraHealthSettings = settings
        self._light: HealthLight = HealthLight('Camera')

    def update(self, now: float) -> None:
        """The light from the cameras' statuses. Cheap; call it on the render tick, at its time `now` (s)."""
        self._light.update(now, [source.status() for source in self._sources])
        self.settings.reason = self._light.reason
        self.settings.health = self._light.health
