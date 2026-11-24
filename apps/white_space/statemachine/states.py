"""The states — one class per StateId, from ``docs/STATES.md`` (the source of truth).

Each state is a ``modules.sequencer`` ``State``: it declares its outgoing transitions (``outgoing``, in priority
order: when several are true the same tick, the first wins) and sets its mix every tick (``mix``: a weighted layer
list the machine forwards to the Compositor). Steady states return constant weights; the states between them blend
by their own ``progress`` — their duration *is* the blend's duration. S9–S11 are the exception: their fade lives in
the ``beam_wind_down`` layer (constant mix; the layer owns the timed fade) and they exit once that fade is complete
and the playhead lock holds.

Mix-authoring rules:
- A layer at weight 0.0 stays *in* the returned list while it is still part of the look;
  omit it only when done (nothing resets implicitly — resets are explicit via
  ``reset_layers`` in ``enter()``).
- Parameters (layer settings, master): own every one you depend on — snap it in ``enter()``
  or ramp it from its captured current value in ``mix()``; never silently assume it.
"""

from __future__ import annotations

from typing import Callable

import pytweening

from modules.sequencer import State, Transition, after, when

from ..light import LightSettings, LayerId, Mix, MotorMode
from ..light.synth import Envelope
from .settings import StateId, StateMachineSettings
from .machine import StateContext

_FULL = 1.0 - 1e-6       # "reads 1" for a float: an envelope at its top


# -- Easing helpers (weight curves over progress p in [0, 1]; pytweening easings) --

def _clamp(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * _clamp(t)


def _ease(t: float) -> float:
    """Sine ease-in-out on [0,1]."""
    return pytweening.easeInOutSine(_clamp(t))


# -- Base -----------------------------------------------------------------------

class StateBase(State):
    """One show state: commands ``MOTOR`` on entry, sets its look every tick and declares its transitions. The
    sequencer keeps ``elapsed`` (seconds since entry) and ``prev`` (the state it came from); ``bars`` is the playhead
    bars since entry."""

    MOTOR: MotorMode = MotorMode.BEAM    # commanded on entry

    def __init__(self, id: StateId, settings: StateMachineSettings, light: LightSettings,
                 reset_layers: Callable[[list[LayerId]], None], set_mix: Callable[[Mix], None],
                 set_motor: Callable[[MotorMode | None], None]) -> None:
        self._settings = settings
        self._light = light
        self._reset_layers = reset_layers
        self._set_mix = set_mix
        self._set_motor = set_motor
        self._entered_bars: float = 0.0
        super().__init__(id, self.outgoing())

    def outgoing(self) -> list[Transition]:
        """The transitions out, in priority order."""
        return []

    def enter(self, ctx: StateContext | None = None) -> None:
        """Commands the motor and starts the bar count; a state that resets layers or captures values to ramp from
        extends it."""
        assert ctx is not None
        self._entered_bars = ctx.playhead_bars
        self._set_motor(self.MOTOR)

    def update(self, ctx: StateContext | None = None) -> None:
        assert ctx is not None
        self._set_mix(self.mix(ctx))

    def mix(self, ctx: StateContext) -> Mix:
        """This tick's look: [(layer, weight), ...]."""
        return []

    def bars(self, ctx: StateContext) -> float:
        """Playhead bars since entry."""
        return ctx.playhead_bars - self._entered_bars

    def progress(self, ctx: StateContext | None = None) -> float:
        """Progress through this state (0..1); 1.0 for open-ended steady states."""
        return 1.0

    @staticmethod
    def _ramp(p: float, delta: float, forward: bool) -> float:
        """Advance or wind back a bidirectional ramp by ``delta``, clamped to [0, 1]."""
        return _clamp(p + delta if forward else p - delta)


# -- Steady states ---------------------------------------------------------------

class OffState(StateBase):
    """S0 — OFF. See docs/STATES.md."""
    MOTOR = MotorMode.BEAM

    def mix(self, ctx: StateContext) -> Mix:
        return []                       # empty mix: dark

    def outgoing(self) -> list[Transition]:
        return [when(lambda c: not c.blackout and c.is_playhead_locked, StateId.OFF_IDLE)]


class IdleState(StateBase):
    """S2 — IDLE. See docs/STATES.md."""
    MOTOR = MotorMode.BEAM

    def mix(self, ctx: StateContext) -> Mix:
        return [(LayerId.beam_playhead, 1.0), (LayerId.beam_blue_sound, 1.0)]

    def outgoing(self) -> list[Transition]:
        return [when(lambda c: c.hit, StateId.INTRO),                  # swept on arrival → the intro begins
                when(lambda c: c.players > 0, StateId.IDLE_INTRO)]


class IdleIntroState(StateBase):
    """S3 — IDLE_INTRO. See docs/STATES.md."""
    MOTOR = MotorMode.BEAM

    def mix(self, ctx: StateContext) -> Mix:
        return [(LayerId.beam_playhead, 1.0), (LayerId.beam_blue_sound, 1.0)]

    def outgoing(self) -> list[Transition]:
        return [when(lambda c: c.hit, StateId.INTRO),
                when(lambda c: c.players == 0, StateId.INTRO_IDLE)]   # left before being hit → wind back via INTRO_IDLE


class IntroState(StateBase):
    """S4 — INTRO. See docs/STATES.md."""
    MOTOR = MotorMode.BEAM

    def __init__(self, *args) -> None:
        self._armed: bool = True                      # the spin-up condition counts; disarmed after PLAY_INTRO
        self._unsynced_since: float | None = None     # disarmed: elapsed at which the hits last fell out of sync
        super().__init__(*args)

    def enter(self, ctx: StateContext | None = None) -> None:
        super().enter(ctx)
        self._reset_layers([LayerId.beam_flash])   # no stale flash decay from a previous cycle
        # After the sync end the room is still posing: the intro arms only once the hits have been
        # out of sync for the grace period. From everywhere else the first alike hits count at once.
        self._armed = self.prev != StateId.PLAY_INTRO or self._settings.intro_grace_seconds <= 0.0
        self._unsynced_since = None

    def mix(self, ctx: StateContext) -> Mix:
        if not self._armed:
            if ctx.sync_hits >= self._settings.min_players:
                self._unsynced_since = None                   # alike again: the grace restarts
            elif self._unsynced_since is None:
                self._unsynced_since = self.elapsed
            elif self.elapsed - self._unsynced_since >= self._settings.intro_grace_seconds:
                self._armed = True
        return [(LayerId.beam_playhead, self._settings.dim_level), (LayerId.beam_flash, 1.0)]

    def _spins_up(self, ctx: StateContext) -> bool:
        """The players heard the same sound min_players times in a row: that many alike hits launch the spin-up."""
        return self._armed and ctx.sync_hits >= self._settings.min_players and ctx.players >= self._settings.min_players

    def outgoing(self) -> list[Transition]:
        return [when(lambda c: c.players == 0, StateId.INTRO_IDLE),    # before the session timeout: an empty room never spins up
                when(self._spins_up, StateId.INTRO_PLAY),
                when(lambda c: c.session and self.elapsed >= self._settings.session.intro_seconds, StateId.INTRO_PLAY)]

    def progress(self, ctx: StateContext | None = None) -> float:
        """Disarmed: the grace as it is waited out (0 → 1 while the hits stay out of sync); 1.0 armed."""
        if self._armed:
            return 1.0
        if self._unsynced_since is None:
            return 0.0
        return _clamp((self.elapsed - self._unsynced_since) / self._settings.intro_grace_seconds)


class PlayState(StateBase):
    """S7 — PLAY. See docs/STATES.md."""
    MOTOR = MotorMode.PROJECTION

    def __init__(self, *args) -> None:
        self._hold = Envelope()                       # the sync end's hold: builds while group sync holds, drains while not
        super().__init__(*args)

    def enter(self, ctx: StateContext | None = None) -> None:
        super().enter(ctx)
        self._hold.reset()                            # no layer reset: PLAY inherits the running instrument

    def mix(self, ctx: StateContext) -> Mix:
        # A break in group sync drains the hold over the release instead of clearing it, so one pair
        # flickering under the band costs seconds, not the whole hold.
        self._hold.update(ctx.group_sync, ctx.dt, self._settings.play_group_sync_seconds,
                          self._settings.play_group_sync_release_seconds)
        return [(LayerId.pose_instrument, 1.0)]

    def outgoing(self) -> list[Transition]:
        s = self._settings
        return [when(lambda c: c.session and self.elapsed >= s.session.play_seconds, StateId.END),   # a session plays out its time, whatever the count
                when(lambda c: not c.session and c.players < s.min_players, StateId.END),
                # The hold has built: the sync end, the wind-down to the intro.
                when(lambda c: not c.session and s.play_group_sync_seconds > 0.0 and self._hold.level >= _FULL,
                     StateId.PLAY_INTRO)]

    def progress(self, ctx: StateContext | None = None) -> float:
        """The sync end's hold, 0 → 1."""
        return self._hold.level


# -- States between the steady ones (ramps, a spin-up, wind-downs) ---------------------

class OffIdleState(StateBase):
    """S1 — OFF_IDLE. See docs/STATES.md."""
    MOTOR = MotorMode.BEAM

    def mix(self, ctx: StateContext) -> Mix:
        e = _ease(self.progress(ctx))
        return [(LayerId.beam_playhead, e), (LayerId.beam_blue_sound, e)]

    def outgoing(self) -> list[Transition]:
        return [when(lambda c: c.hit, StateId.INTRO),                  # swept mid-wake → the intro begins
                when(lambda c: self.bars(c) >= self._settings.off_idle_bars, StateId.IDLE)]

    def progress(self, ctx: StateContext | None = None) -> float:
        assert ctx is not None
        return _clamp(self.bars(ctx) / self._settings.off_idle_bars)


class IntroIdleState(StateBase):
    """S5 — INTRO_IDLE. See docs/STATES.md."""
    MOTOR = MotorMode.BEAM

    def __init__(self, *args) -> None:
        self._start_playhead: float = 0.0
        self._start_sound: float = 0.0
        super().__init__(*args)
        self._start_playhead = self._settings.dim_level

    def enter(self, ctx: StateContext | None = None) -> None:
        super().enter(ctx)
        # Ramp from where the show was: DIM line and no sound visuals from INTRO, both
        # already full on the IDLE_INTRO pass-through.
        from_intro = self.prev == StateId.INTRO
        self._start_playhead = self._settings.dim_level if from_intro else 1.0
        self._start_sound = 0.0 if from_intro else 1.0

    def mix(self, ctx: StateContext) -> Mix:
        e = _ease(self.progress(ctx))
        return [(LayerId.beam_playhead, _lerp(self._start_playhead, 1.0, e)),
                (LayerId.beam_blue_sound, _lerp(self._start_sound, 1.0, e))]

    def outgoing(self) -> list[Transition]:
        return [when(lambda c: c.hit, StateId.INTRO),                  # someone returned and was swept mid-fade → back to the intro
                when(lambda c: self.bars(c) >= self._settings.intro_idle_bars, StateId.IDLE)]

    def progress(self, ctx: StateContext | None = None) -> float:
        assert ctx is not None
        return _clamp(self.bars(ctx) / self._settings.intro_idle_bars)


class IntroPlayState(StateBase):
    """S6 — INTRO_PLAY. See docs/STATES.md."""
    MOTOR = MotorMode.PROJECTION

    def __init__(self, *args) -> None:
        self._projecting_elapsed: float | None = None
        super().__init__(*args)

    def enter(self, ctx: StateContext | None = None) -> None:
        super().enter(ctx)
        # A new show cycle's instrument starts clean (patterns and sync fill alike).
        # Deliberately NOT in PLAY's enter — PLAY is re-entered from END's wind-back
        # and must inherit the running instrument.
        self._reset_layers([LayerId.pose_instrument])
        self._projecting_elapsed = None

    def mix(self, ctx: StateContext) -> Mix:
        if self._projecting_elapsed is None and ctx.is_projecting:
            self._projecting_elapsed = self.elapsed      # the projection shows — hard mix now
        if self._projecting_elapsed is None:
            return [(LayerId.beam_playhead, self._settings.dim_level)]   # not projecting yet: hold INTRO's dim line
        remaining = max(self._settings.spin_up_seconds - self._projecting_elapsed, 1e-6)
        blue = _ease((self.elapsed - self._projecting_elapsed) / remaining)
        return [(LayerId.pose_instrument, (1.0, blue))]

    def outgoing(self) -> list[Transition]:
        return [after(lambda: self._settings.spin_up_seconds, StateId.PLAY)]

    def progress(self, ctx: StateContext | None = None) -> float:
        return _clamp(self.elapsed / self._settings.spin_up_seconds)


class EndState(StateBase):
    """S8 — END. See docs/STATES.md."""
    MOTOR = MotorMode.PROJECTION

    def __init__(self, *args) -> None:
        self._p: float = 0.0
        self._last_bars: float = 0.0
        super().__init__(*args)

    def enter(self, ctx: StateContext | None = None) -> None:
        super().enter(ctx)
        assert ctx is not None
        self._p = 0.0
        self._last_bars = ctx.playhead_bars

    def mix(self, ctx: StateContext) -> Mix:
        forward = ctx.players < self._settings.min_players or ctx.session
        dbar = ctx.playhead_bars - self._last_bars          # the bars since the last tick in this state; 0 on entry
        self._last_bars = ctx.playhead_bars
        self._p = self._ramp(self._p, dbar / self._settings.end_bars, forward)
        # One ramp gives both CSV behaviors: the flood crosses the white to full while the
        # blue fades out with the instrument (the instrument is the only blue source).
        return [(LayerId.pose_instrument, 1.0 - self._p),
                (LayerId.flood, pytweening.easeOutSine(_clamp(self._p)))]

    def outgoing(self) -> list[Transition]:
        s = self._settings
        return [when(lambda c: self._p >= 1.0 and c.players > 0, StateId.END_INTRO),
                when(lambda c: self._p >= 1.0, StateId.END_IDLE),
                when(lambda c: self._p <= 0.0 and not c.session and c.players >= s.min_players, StateId.PLAY)]

    def progress(self, ctx: StateContext | None = None) -> float:
        return self._p


class WindDownStateBase(StateBase):
    """Shared S9–S11 engine: the dying wall. The mix is constant — the wall layer ``LAYER``
    (``beam_wind_down``; S11 the strobing ``beam_sync_wind_down``), reset on entry, owns the
    whole fade, timed over its ``spin_down_seconds`` — and the landing look sits underneath,
    revealed as the wall dies. Exit: the fade complete and the playhead lock (the landing
    state needs a live playhead). Progress is the layer's own fade readout, so OSC
    state_progress rides the actual fade."""
    MOTOR = MotorMode.BEAM
    TARGET: StateId
    LAYER: LayerId = LayerId.beam_wind_down       # the wall this state dies under

    def enter(self, ctx: StateContext | None = None) -> None:
        super().enter(ctx)
        self._reset_layers([self.LAYER])            # restart the fade at the full wall

    def outgoing(self) -> list[Transition]:
        return [when(lambda c: c.is_playhead_locked and self.progress(c) >= 1.0, self.TARGET)]

    def progress(self, ctx: StateContext | None = None) -> float:
        return getattr(self._light.beam_layers, self.LAYER.name).progress


class EndIntroState(WindDownStateBase):
    """S9 — END_INTRO. See docs/STATES.md."""
    TARGET = StateId.INTRO

    def mix(self, ctx: StateContext) -> Mix:
        return [(LayerId.beam_wind_down, 1.0), (LayerId.beam_playhead, self._settings.dim_level)]


class EndIdleState(WindDownStateBase):
    """S10 — END_IDLE. See docs/STATES.md."""
    TARGET = StateId.IDLE

    def mix(self, ctx: StateContext) -> Mix:
        return [(LayerId.beam_wind_down, 1.0), (LayerId.beam_playhead, 1.0),
                (LayerId.beam_blue_sound, self.progress(ctx))]


class PlayIntroState(WindDownStateBase):
    """S11 — PLAY_INTRO. See docs/STATES.md."""
    TARGET = StateId.INTRO
    LAYER = LayerId.beam_sync_wind_down           # the strobing wall: the sync strobe carries across

    def enter(self, ctx: StateContext | None = None) -> None:
        StateBase.enter(self, ctx)
        # The strobing wall restarts full, and the instrument is done: PLAY_INTRO never returns to
        # PLAY (the layer is not drawn again before S6 resets it). The gate is the pipeline's and
        # keeps reading the room; PLAY's hold starts fresh at its next entry.
        self._reset_layers([LayerId.beam_sync_wind_down, LayerId.pose_instrument])

    def mix(self, ctx: StateContext) -> Mix:
        return [(LayerId.beam_sync_wind_down, 1.0), (LayerId.beam_playhead, self._settings.dim_level)]


# -- Registry (total over StateId) ----------------------------------------------

STATES: dict[StateId, type[StateBase]] = {
    StateId.OFF:        OffState,
    StateId.OFF_IDLE:   OffIdleState,
    StateId.IDLE:       IdleState,
    StateId.IDLE_INTRO: IdleIntroState,
    StateId.INTRO:      IntroState,
    StateId.INTRO_IDLE: IntroIdleState,
    StateId.INTRO_PLAY: IntroPlayState,
    StateId.PLAY:       PlayState,
    StateId.END:        EndState,
    StateId.END_INTRO:  EndIntroState,
    StateId.END_IDLE:   EndIdleState,
    StateId.PLAY_INTRO: PlayIntroState,
}
