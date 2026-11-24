"""Sequencer: a flat UML state machine, ticked by its app."""

import logging
from collections.abc import Callable, Hashable, Iterable, Sequence
from threading import Lock
from typing import Any

from modules.utils import Broadcast

from .sequencer_state import SequencerState
from .state import FINAL, After, On, State, Transition, When, _Final

logger = logging.getLogger(__name__)


class Sequencer:
    """Holds the current state and switches on its transitions at each `update(timestamp, inputs)`; no clock or thread
    of its own. Each tick: the requests (goto, events) one at a time, the shared transitions, the state's `update`,
    then its transitions; a switch exits the old state and enters the new, whose `update` then runs in the same tick.
    `goto`, `submit_event` and `set_pause` come from any thread and are taken at the next tick. A transition to
    `FINAL` ends the machine on its state at progress 1, until a goto. Each tick a `SequencerState` goes to the state
    callbacks, on the tick's thread."""

    def __init__(self, states: Iterable[State], initial: int, shared: Sequence[Transition] = ()) -> None:
        self._states: dict[int, State] = {state.id: state for state in states}
        if int(initial) not in self._states:
            raise ValueError(f"initial state {initial} is not among the states")
        self._shared: list[Transition] = list(shared)
        self._initial: int = int(initial)

        self._current: State = self._states[self._initial]
        self._started: bool = False
        self._done: bool = False
        self._entered_at: float = 0.0
        self._paused_for: float = 0.0           # seconds paused since entry
        self._paused_since: float | None = None
        self._now: float = 0.0

        self._lock = Lock()
        self._requests: list[tuple[str, Any]] = []
        self._pause: bool = False
        self.dropped_events: int = 0            # events no transition took

        self._state_callbacks: Broadcast[[SequencerState]] = Broadcast(name='sequencer state')

    # -- Requests, from any thread --------------------------------------------

    def goto(self, state: int | _Final) -> None:
        """Switch to `state` at the next tick; `FINAL` ends the machine on its current state."""
        with self._lock:
            self._requests.append(('goto', state))

    def submit_event(self, event: Hashable) -> None:
        """An event for the next tick: the first transition `on(event)` takes it, else it is dropped."""
        with self._lock:
            self._requests.append(('event', event))

    def set_pause(self, paused: bool) -> None:
        """Pause: time stops and the state's transitions wait; `update`, goto and the shared transitions still act."""
        with self._lock:
            self._pause = paused

    @property
    def done(self) -> bool:
        """True once a transition to `FINAL` has ended the machine."""
        with self._lock:
            return self._done

    @property
    def state(self) -> int:
        """The current state's id."""
        return self._current.id

    def add_state_callback(self, callback: Callable[[SequencerState], None]) -> None:
        self._state_callbacks.add_callback(callback)

    def remove_state_callback(self, callback: Callable[[SequencerState], None]) -> None:
        self._state_callbacks.remove_callback(callback)

    # -- Tick -------------------------------------------------------------------

    def update(self, timestamp: float, inputs: Any = None) -> None:
        """One tick at `timestamp` (`perf_counter`), with the app's `inputs` for the states and their guards."""
        self._now = timestamp
        with self._lock:
            requests, self._requests = self._requests, []
            paused = self._pause

        if not self._started:
            self._started = True
            self._enter(self._initial, None, inputs)

        self._update_pause(paused)

        for kind, value in requests:
            if kind == 'goto':
                self._goto(value, inputs)
            else:
                self._event(value, paused, inputs)

        if not self._is_done():
            self._fire_first(self._shared, inputs, include_after=not paused)
        if not self._is_done():
            self._set_elapsed()
            self._current.update(inputs)
            if not paused and self._fire_first(self._current.transitions, inputs, include_after=True):
                if not self._is_done():
                    self._current.update(inputs)

        self._set_elapsed()
        self._state_callbacks(self._snapshot(inputs))

    # -- Internals --------------------------------------------------------------

    def _is_done(self) -> bool:
        with self._lock:
            return self._done

    def _update_pause(self, paused: bool) -> None:
        if paused and self._paused_since is None:
            self._paused_since = self._now
        elif not paused and self._paused_since is not None:
            self._paused_for += self._now - self._paused_since
            self._paused_since = None

    def _set_elapsed(self) -> None:
        paused = self._paused_for + (self._now - self._paused_since if self._paused_since is not None else 0.0)
        self._current.elapsed = max(self._now - self._entered_at - paused, 0.0)

    def _goto(self, target: int | _Final, inputs: Any) -> None:
        if target is FINAL:
            self._end()
            return
        if self._is_done():
            with self._lock:
                self._done = False
        self._switch(target, inputs)

    def _event(self, event: Hashable, paused: bool, inputs: Any) -> None:
        if self._is_done():
            self.dropped_events += 1
            return
        candidates = self._shared if paused else self._shared + self._current.transitions
        for transition in candidates:
            if isinstance(transition.trigger, On) and transition.trigger.event == event:
                self._take(transition, inputs)
                return
        self.dropped_events += 1

    def _fire_first(self, transitions: Sequence[Transition], inputs: Any, include_after: bool) -> bool:
        """Take the first transition whose time or change event fires; True when one did."""
        self._set_elapsed()
        for transition in transitions:
            trigger = transition.trigger
            if isinstance(trigger, After):
                if include_after and self._current.elapsed >= trigger.seconds():
                    self._take(transition, inputs)
                    return True
            elif isinstance(trigger, When):
                if trigger.guard(inputs):
                    self._take(transition, inputs)
                    return True
        return False

    def _take(self, transition: Transition, inputs: Any) -> None:
        target = transition.resolve()
        if target is FINAL:
            self._end()
        else:
            self._switch(target, inputs)

    def _end(self) -> None:
        with self._lock:
            self._done = True

    def _switch(self, target: int | _Final, inputs: Any) -> None:
        assert not isinstance(target, _Final)
        if int(target) not in self._states:
            logger.error("Sequencer: no state %s, staying in %s", target, self._current.id)
            return
        self._set_elapsed()
        self._current.exit(inputs)
        self._enter(int(target), self._current.id, inputs)

    def _enter(self, target: int, prev: int | None, inputs: Any) -> None:
        self._current = self._states[target]
        self._current.prev = prev
        self._entered_at = self._now
        self._paused_for = 0.0
        if self._paused_since is not None:
            self._paused_since = self._now
        self._current.elapsed = 0.0
        self._current.enter(inputs)

    def _snapshot(self, inputs: Any) -> SequencerState:
        done = self._is_done()
        progress = 1.0 if done else min(max(self._current.progress(inputs), 0.0), 1.0)
        return SequencerState(state=self._current.id, state_progress=progress, elapsed=self._current.elapsed, done=done)
