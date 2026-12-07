"""Playlist: a show-control cue list on a `Sequencer`, each state running its seconds and going on to the next."""

from collections.abc import Callable, Iterable, Sequence
from enum import IntEnum

from .sequencer import Sequencer
from .sequencer_state import SequencerState
from .state import FINAL, FinalState, State, after, on


class PlaylistEvent(IntEnum):
    """The events a playlist submits to its sequencer."""
    NEXT = 0


class PlaylistState(State[None]):
    """A state that only waits its seconds."""

    def update(self, inputs: None) -> None:
        pass


class Playlist:
    """The app's states played in `order()`, each for `seconds(state)`, all read when used, so a change counts from
    the next transition. Start goes to the first, each state's time to the next, the last's to `FINAL`, or with
    `loop()` back to the first. Next skips; stop ends the playlist as if it had run out, on the last state. It starts
    done, on the last state."""

    def __init__(self, states: Iterable[int], order: Callable[[], Sequence[int]],
                 seconds: Callable[[int], float], loop: Callable[[], bool]) -> None:
        self._order = order
        self._seconds = seconds
        self._loop = loop
        ids = [int(state) for state in states]
        listed = [state for state in self._list() if state in ids]
        self._sequencer: Sequencer[None] = Sequencer(
            [PlaylistState(id, [after(self._seconds_of(id), self._next_of(id)),
                                on(PlaylistEvent.NEXT, self._next_of(id))]) for id in ids],
            initial=listed[-1] if listed else ids[-1])
        self._sequencer.goto(FINAL)

    # -- Requests, from any thread --------------------------------------------

    def start(self) -> None:
        """From done, to the first state; running, nothing."""
        order = self._list()
        if self._sequencer.done and order:
            self._sequencer.goto(order[0])

    def stop(self) -> None:
        """Running, to the last state and done; done, nothing."""
        if not self._sequencer.done:
            self._sequencer.goto(self._last())
            self._sequencer.goto(FINAL)

    def next(self) -> None:
        """To the next state, as if this one had run out."""
        self._sequencer.submit_event(PlaylistEvent.NEXT)

    # -- Tick and output ----------------------------------------------------------

    def update(self, timestamp: float) -> None:
        self._sequencer.update(timestamp, None)

    def add_state_callback(self, callback: Callable[[SequencerState], None]) -> None:
        self._sequencer.add_state_callback(callback)

    def remove_state_callback(self, callback: Callable[[SequencerState], None]) -> None:
        self._sequencer.remove_state_callback(callback)

    def progress(self, snapshot: SequencerState) -> float:
        """The playlist's progress, 0 to 1: the seconds of the states before this one plus its elapsed, over the total;
        1 when done."""
        if snapshot.done:
            return 1.0
        order = self._list()
        total = sum(self._seconds(state) for state in order)
        if total <= 0.0 or snapshot.state not in order:
            return 0.0
        before = sum(self._seconds(state) for state in order[:order.index(snapshot.state)])
        elapsed = min(snapshot.elapsed, self._seconds(snapshot.state))
        return min((before + elapsed) / total, 1.0)

    # -- Internals --------------------------------------------------------------

    def _list(self) -> list[int]:
        return [int(state) for state in self._order()]

    def _last(self) -> int:
        order = self._list()
        return order[-1] if order else self._sequencer.state

    def _seconds_of(self, state: int) -> Callable[[], float]:
        return lambda: self._seconds(state)

    def _next_of(self, state: int) -> Callable[[], int | FinalState]:
        def pick() -> int | FinalState:
            order = self._list()
            if state not in order:
                return FINAL
            index = order.index(state) + 1
            if index < len(order):
                return order[index]
            return order[0] if self._loop() else FINAL
        return pick
