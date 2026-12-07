"""StateMachine — the installation's single decision maker.

The states designed in ``docs/STATES.md`` (the source of truth), played on a ``modules.sequencer`` ``Sequencer``:
progress-driven *within* a state, condition-driven *between* states. Each tick (on the Conductor's light thread) it
builds a ``StateContext`` from the board (the LERP poses: the players present and this tick's hit on them; the LERP
group record: the hit streak ``HitSync`` writes — how many hits in a row struck alike poses — and the group sync, the
pipeline's gate on the group's similarity, both as this tick wrote them; and the playhead's content clock and lock
signals) and ticks the sequencer with it, which lets the active state set its mix, takes its transitions and sends
a ``SequencerState`` snapshot for the board and OSC sound. It reads the board only; the hit, the streak and the gate
are the pipeline's (``pose/hit.py``, ``pose/hit_sync.py``, ``pose.similarity.group_sync``).

The machine is the only component that talks to the Conductor, through three explicit
command callables: ``set_mix`` (the mix), ``reset_layers`` (explicit layer resets), and
``set_motor`` (the motor command; ``None`` relinquishes — the motor stops).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from modules.pose import GroupSync
from modules.sequencer import Sequencer, SequencerState, when

from ..board import RenderBoard
from ..light import LightSettings, LayerId, Mix, MotorMode, Tick
from ..pose import Hit, HitStreak
from .settings import StateId, StateMachineSettings, ManualSettings

import logging
logger = logging.getLogger(__name__)


@dataclass
class StateContext:
    """Per-tick inputs handed to the active state and its guards — the tick's clock, the content clock, and
    conditions. The state's own time since entry is the sequencer's (``State.elapsed``, ``StateBase.bars``)."""
    playhead_bars: float    # the playhead's content clock, in bars
    dt:      float          # this tick's dt (bidirectional ramps integrate these)
    players: int            # live player count (the dummy excluded)
    sync_hits: int          # hits in a row, within one round, that struck alike poses (HitSync's streak, on the record)
    hit:     bool           # this tick the playhead is closest to a live player (a pose's Hit: the flash tick)
    group_sync: bool        # the group in sync: the pipeline's gate on the group's similarity, this tick's
                            # (GroupSync on the LERP group record — PLAY's sync end)
    session: bool           # session mode active — states consult it in their transitions
    blackout: bool          # the pinned blackout toggle — OFF stays put while pinned and
                            # wakes through OFF_IDLE once released and the playhead lock holds
    is_playhead_locked: bool  # playhead lock: the sweep tracks the measured rotation at BEAM
                              # (stale-proof after a spin-down — OFF and S9–S11 exit on it)
    is_projecting: bool     # PROJECTION commanded and the sensor silent: the bar is fast enough
                            # for the projection to show (S6's swap to the instrument)


class StateMachine:
    """Runs the installation's states; see the module docstring. ``update()`` is ticked from
    ``conductor.add_update_callback`` — everything runs on the light thread and every input is
    read from the board there, so composing needs no locking."""

    def __init__(self, settings: StateMachineSettings, light: LightSettings, board: RenderBoard,
                 set_mix: Callable[[Mix], None],
                 reset_layers: Callable[[list[LayerId]], None],
                 set_motor: Callable[[MotorMode | None], None],
                 pose_stage: int) -> None:
        self._settings = settings
        self._board = board
        self._pose_stage = pose_stage
        self._current: StateId = StateId.OFF     # the state last written

        from .states import STATES   # local import: states.py imports from this module
        states = [cls(id, settings, light, reset_layers, set_mix, set_motor) for id, cls in STATES.items()]
        # The state machine always starts in OFF (dark, motor BEAM) and wakes through OFF_IDLE once the
        # playhead has locked. `manual.select` is only the goto target, entered on `goto`, never
        # at start. Nothing in the settings file is forced: a saved hold or blackout comes back as saved.
        # Pinning blackout is OFF's entry door: from anywhere, beating hold and goto. Leaving OFF is a
        # normal condition — OffState wakes through OFF_IDLE once the toggle is released and the lock holds.
        self._sequencer: Sequencer[StateContext] = Sequencer(states, initial=StateId.OFF,
                                    shared=[when(self._blackout_entry, StateId.OFF)])
        self._sequencer.add_state_callback(self._on_state)

        settings.manual.bind(ManualSettings.goto, self._on_goto)

    # -- Lifecycle -----------------------------------------------------------

    def stop(self) -> None:
        """Teardown — unbind the settings callbacks (no thread of its own)."""
        self._settings.manual.unbind(ManualSettings.goto, self._on_goto)

    # -- Settings callbacks --------------------------------------------------

    def _on_goto(self, value: bool) -> None:
        if value:
            self._sequencer.goto(StateId(int(self._settings.manual.select)))

    # -- Tick (light thread, via conductor.add_update_callback) ---------------

    def update(self, tick: Tick) -> None:
        """One light tick: its ``now`` is the machine's clock (the state's elapsed time, the ramps' dt)."""
        signals = self._board.get_playhead_signals()

        # The people present are the people with a pose: the panoramic tracker's `lost_timeout` decides.
        frames = self._board.get_frames(self._pose_stage)
        players = len(frames)
        # This tick's hit and the hit streak: the pipeline's, on the LERP poses and group record just written.
        hit = any(frame[Hit].on for frame in frames.values())
        group = self._board.get_group(self._pose_stage)
        ctx = StateContext(
            playhead_bars=signals.bars,
            dt=tick.dt,
            players=players,
            sync_hits=group[HitStreak].hits,
            hit=hit,
            group_sync=group[GroupSync].on,
            session=self._settings.session.enabled,
            blackout=self._settings.blackout,
            is_playhead_locked=signals.is_locked,
            is_projecting=signals.is_projecting,
        )
        self._settings.players = players
        self._sequencer.set_pause(self._settings.manual.hold)
        self._sequencer.update(tick.now, ctx)

    def _blackout_entry(self, ctx: StateContext) -> bool:
        return ctx.blackout and self._sequencer.state != StateId.OFF

    def _on_state(self, state: SequencerState) -> None:
        if self._current != state.state:
            logger.debug("state %s → %s", self._current.name, StateId(state.state).name)
        self._current = StateId(state.state)
        self._settings.current = self._current
        self._settings.progress = state.state_progress

    # -- State callbacks -------------------------------------------------------

    def add_state_callback(self, callback: Callable[[SequencerState], None]) -> None:
        self._sequencer.add_state_callback(callback)

    def remove_state_callback(self, callback: Callable[[SequencerState], None]) -> None:
        self._sequencer.remove_state_callback(callback)
