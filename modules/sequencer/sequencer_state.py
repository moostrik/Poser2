"""SequencerState: the snapshot a `Sequencer` sends each tick."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SequencerState:
    """The current state, its progress (0 to 1), the seconds since it was entered, and whether the machine is done."""
    state: int
    state_progress: float
    elapsed: float
    done: bool
