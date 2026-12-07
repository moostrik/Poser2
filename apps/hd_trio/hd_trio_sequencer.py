"""HdTrioSequencer: hd_trio's show, a `Playlist` of its states that the session starts and ends and the panel skips."""

import logging
from collections.abc import Callable

from modules.sequencer import Playlist, SequencerState
from modules.utils import Broadcast

from .settings import HdTrioSequencerSettings, HdTrioState

logger = logging.getLogger(__name__)


class HdTrioSequencer:
    """Plays the panel's `states` for their `durations`, ticked by the render loop. Its start and end, and the panel's
    skip, go to the playlist; its read-only fields follow each tick. When the show ends it calls its end callbacks."""

    def __init__(self, settings: HdTrioSequencerSettings) -> None:
        self.settings = settings
        self.playlist = Playlist(HdTrioState, lambda: self.settings.states, self._seconds, lambda: self.settings.loop)
        self._done = True
        self._end_callbacks: Broadcast[[]] = Broadcast(name='HdTrioSequencer end')

        self.playlist.add_state_callback(self._on_state)
        settings.bind(HdTrioSequencerSettings.skip, self._on_skip)

    def stop(self) -> None:
        """Teardown: the settings bindings go."""
        self.settings.unbind(HdTrioSequencerSettings.skip, self._on_skip)

    def start_show(self) -> None:
        """Start the show at the next tick, from any thread; a running show goes on."""
        self.playlist.start()

    def end_show(self) -> None:
        """End the show at the next tick, from any thread, as if it had run out; an ended show stays."""
        self.playlist.stop()

    def update(self, timestamp: float) -> None:
        """One tick of the show at `timestamp` (`perf_counter`)."""
        self.playlist.update(timestamp)

    def add_state_callback(self, callback: Callable[[SequencerState], None]) -> None:
        self.playlist.add_state_callback(callback)

    def remove_state_callback(self, callback: Callable[[SequencerState], None]) -> None:
        self.playlist.remove_state_callback(callback)

    def add_end_callback(self, callback: Callable[[], None]) -> None:
        """Called on the render's tick when the show has ended: run out or stopped."""
        self._end_callbacks.add_callback(callback)

    def progress(self, snapshot: SequencerState) -> float:
        """The show's progress, 0 to 1."""
        return self.playlist.progress(snapshot)

    def _seconds(self, state: int) -> float:
        durations = self.settings.durations
        return float(durations[state]) if 0 <= state < len(durations) else 0.0

    def _on_skip(self, value: bool) -> None:
        if value:
            self.playlist.next()

    def _on_state(self, snapshot: SequencerState) -> None:
        self.settings.state = HdTrioState(snapshot.state)
        self.settings.state_progress = snapshot.state_progress
        self.settings.progress = self.playlist.progress(snapshot)
        if snapshot.done and not self._done:
            self._end_callbacks()
        self._done = snapshot.done
