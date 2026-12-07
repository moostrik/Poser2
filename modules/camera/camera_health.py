"""The rig's camera health: the worst camera's verdict, as one light."""

import logging
from collections.abc import Sequence

from modules.settings import BaseSettings, Field, Pinned, Widget
from modules.utils import START_TIME, Verdict

from .camera_status import CameraStatus, HasCameraStatus

logger = logging.getLogger(__name__)


class CameraHealthSettings(BaseSettings):
    """The rig's one light on its cameras."""
    reason:          Field[str]      = Field("", access=Field.DISPLAY, visible=False, description="Each camera that is off, with its reason")
    health:          Field[Verdict]  = Field(Verdict.GREY, access=Field.DISPLAY, pinned=Pinned.MAIN, widget=Widget.status, reason=reason,
                                          label="camera", description="The worst camera's verdict; its group and the log say why")


class CameraHealth:
    """The cameras' verdicts combined into the rig's one light: the worst camera's, gray for `START_TIME` after the
    first update, as a camera takes seconds to open; as a camera's verdict turns worse, its reason in the log, and each
    camera that is off with its reason in the light's."""

    def __init__(self, sources: Sequence[HasCameraStatus], settings: CameraHealthSettings) -> None:
        self._sources: Sequence[HasCameraStatus] = sources
        self.settings: CameraHealthSettings = settings
        self._verdicts: list[Verdict] = [Verdict.GREEN] * len(sources)     # each camera's at the last update
        self._started: float | None = None

    def update(self, now: float) -> None:
        """The light from the cameras' statuses. Cheap; call it on the render tick, at its time `now` (s)."""
        if self._started is None:
            self._started = now
        if now - self._started < START_TIME:
            return
        statuses: list[CameraStatus] = [source.status() for source in self._sources]
        for index, status in enumerate(statuses):
            if status.verdict > max(self._verdicts[index], Verdict.GREEN):
                logger.warning("Camera health: camera %d: %s", index, status.reason)
            self._verdicts[index] = status.verdict
        self.settings.reason = '; '.join(f'camera {index}: {status.reason}' for index, status in enumerate(statuses)
                                         if status.verdict > Verdict.GREEN)
        self.settings.health = max([Verdict.GREEN, *self._verdicts])
