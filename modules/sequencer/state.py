"""State and its transitions: `after`, `when` and `on`, UML's time, change and signal events."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any


class FinalState:
    """UML's final state: a transition to it ends the machine."""
    def __repr__(self) -> str:
        return 'FINAL'


FINAL = FinalState()

Target = int | FinalState | Callable[[], 'int | FinalState']     # a callable is UML's choice: the target picked when it fires


@dataclass(frozen=True, slots=True)
class After:
    """A time event: fires once the state has run `seconds()`, read when used."""
    seconds: Callable[[], float]


@dataclass(frozen=True, slots=True)
class When:
    """A change event: fires on the first tick `guard(inputs)` is true."""
    guard: Callable[[Any], bool]


@dataclass(frozen=True, slots=True)
class On:
    """A signal event: fires when `event` is submitted."""
    event: Hashable


@dataclass(frozen=True, slots=True)
class Transition:
    """A trigger and the state it leads to."""
    trigger: After | When | On
    target: Target

    def resolve(self) -> 'int | FinalState':
        """The target; a choice is picked now."""
        return self.target() if callable(self.target) else self.target


def after(seconds: float | Callable[[], float], target: Target) -> Transition:
    """A transition after `seconds`, a number or a callable read when used."""
    read = seconds if callable(seconds) else (lambda: seconds)
    return Transition(After(read), target)


def when(guard: Callable[[Any], bool], target: Target) -> Transition:
    """A transition on the first tick `guard(inputs)` is true."""
    return Transition(When(guard), target)


def on(event: Hashable, target: Target) -> Transition:
    """A transition when `event` is submitted."""
    return Transition(On(event), target)


class State[I](ABC):
    """A state of a `Sequencer`: its id, its transitions in priority order, and what it does on entry, each tick and
    on exit, each given the app's inputs `I`. The sequencer keeps `elapsed` (seconds since entry, paused time left
    out) and `prev` (the state it came from, None at the start) up to date before each call."""

    def __init__(self, id: int, transitions: Sequence[Transition] = ()) -> None:
        self.id = int(id)
        self.transitions: list[Transition] = list(transitions)
        self.elapsed: float = 0.0
        self.prev: int | None = None

    def enter(self, inputs: I) -> None:
        """Once, on entry."""

    @abstractmethod
    def update(self, inputs: I) -> None:
        """Each tick: the app's work in this state."""

    def exit(self, inputs: I) -> None:
        """Once, on leaving."""

    def progress(self, inputs: I) -> float:
        """0 to 1: elapsed over the first `after` time; 0 for a state without one."""
        for transition in self.transitions:
            if isinstance(transition.trigger, After):
                seconds = transition.trigger.seconds()
                return 1.0 if seconds <= 0.0 else min(self.elapsed / seconds, 1.0)
        return 0.0
