"""ChunkTimer: splits a recording into chunks of `split_seconds` by firing the shared `split` button."""

import logging
import threading
import time

from modules.settings import BaseSettings, Field, Widget
from modules.utils import Waker

logger = logging.getLogger(__name__)


class ChunkTimerSettings(BaseSettings):
    """The chunk timer's controls; an app shares start, stop, split and split_seconds with its recorders."""
    start:         Field[bool]  = Field(False, widget=Widget.button, description="Start session")
    stop:          Field[bool]  = Field(False, widget=Widget.button, description="Stop session")
    running:       Field[bool]  = Field(False, access=Field.READ, description="Session running")
    split:         Field[bool]  = Field(False, widget=Widget.button, description="Split chunk", visible=False)
    split_seconds: Field[float] = Field(10, min=1, max=60, widget=Widget.number, description="Split recording into chunks of this length (seconds)")


class ChunkTimer:
    """Runs between start and stop and fires `split` every `split_seconds`, on a thread of its own."""

    def __init__(self, settings: ChunkTimerSettings) -> None:
        self.settings = settings
        self._thread: threading.Thread | None = None
        self._stopping = False
        self._waker = Waker()

        settings.bind(ChunkTimerSettings.start, self._on_start)
        settings.bind(ChunkTimerSettings.stop, self._on_stop)

    def stop(self) -> None:
        """Teardown: the settings bindings go and the timer ends."""
        self.settings.unbind(ChunkTimerSettings.start, self._on_start)
        self.settings.unbind(ChunkTimerSettings.stop, self._on_stop)
        self._on_stop()
        self._waker.close()

    def _on_start(self, _=None) -> None:
        if self.settings.running:
            return
        self.settings.running = True
        self._stop_thread()
        self._stopping = False
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ChunkTimer")
        self._thread.start()

    def _on_stop(self, _=None) -> None:
        if not self.settings.running:
            return
        self._stop_thread()
        self.settings.running = False

    def _stop_thread(self) -> None:
        if self._thread is not None:
            self._stopping = True
            self._waker.set()
            self._thread.join()
            self._thread = None

    def _loop(self) -> None:
        chunk_start = time.perf_counter()
        while not self._stopping:
            try:
                deadline = chunk_start + self.settings.split_seconds
                if self._waker.wait(deadline):
                    continue                                    # woken: stopping, or a stale wake
                ChunkTimerSettings.split.fire(self.settings)
                chunk_start = deadline                          # from the deadline, so the chunks do not drift
            except Exception:
                logger.exception("ChunkTimer split failed")
