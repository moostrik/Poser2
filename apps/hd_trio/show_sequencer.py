"""ShowSequencer: hd_trio's show, a `Playlist` of its states that the panel starts, stops and skips."""

import logging
from collections.abc import Callable

from modules.sequencer import Playlist, SequencerState

from .settings import ShowSequencerSettings, ShowState

logger = logging.getLogger(__name__)


class ShowSequencer:
    """Plays the panel's `states` for their `durations`, ticked by the render loop. The panel's start, stop and skip
    go to the playlist; its read-only fields follow each tick. When the show runs out it fires its own `stop`,
    which the session shares, so the recording ends with the show."""

    def __init__(self, settings: ShowSequencerSettings) -> None:
        self.settings = settings
        self.playlist = Playlist(ShowState, lambda: self.settings.states, self._seconds, lambda: self.settings.loop)
        self._done = True

        self.playlist.add_state_callback(self._on_state)
        settings.bind(ShowSequencerSettings.start, self._on_start)
        settings.bind(ShowSequencerSettings.stop, self._on_stop)
        settings.bind(ShowSequencerSettings.skip, self._on_skip)

    def stop(self) -> None:
        """Teardown: the settings bindings go."""
        self.settings.unbind(ShowSequencerSettings.start, self._on_start)
        self.settings.unbind(ShowSequencerSettings.stop, self._on_stop)
        self.settings.unbind(ShowSequencerSettings.skip, self._on_skip)

    def update(self, timestamp: float) -> None:
        """One tick of the show at `timestamp` (`perf_counter`)."""
        self.playlist.update(timestamp)

    def add_state_callback(self, callback: Callable[[SequencerState], None]) -> None:
        self.playlist.add_state_callback(callback)

    def remove_state_callback(self, callback: Callable[[SequencerState], None]) -> None:
        self.playlist.remove_state_callback(callback)

    def progress(self, snapshot: SequencerState) -> float:
        """The show's progress, 0 to 1."""
        return self.playlist.progress(snapshot)

    def _seconds(self, state: int) -> float:
        durations = self.settings.durations
        return float(durations[state]) if 0 <= state < len(durations) else 0.0

    def _on_start(self, _=None) -> None:
        self.playlist.start()

    def _on_stop(self, _=None) -> None:
        self.playlist.stop()

    def _on_skip(self, value: bool) -> None:
        if value:
            self.playlist.next()

    def _on_state(self, snapshot: SequencerState) -> None:
        self.settings.state = ShowState(snapshot.state)
        self.settings.state_progress = snapshot.state_progress
        self.settings.progress = self.playlist.progress(snapshot)
        if snapshot.done and not self._done:
            ShowSequencerSettings.stop.fire(self.settings)      # the shared stop: the session's recorders stop with the show
        self._done = snapshot.done
