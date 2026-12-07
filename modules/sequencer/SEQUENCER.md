# Sequencer

A sequence's states and when it moves between them, as one flat state machine its app ticks. The model is textbook:
the State pattern for what a state does, the UML state machine for its transitions, and the show-control cue list for
a timed sequence. Hierarchy adds no power over a flat machine, so there is none.

## Building a sequence on it

1. Give each state an id from the app's `IntEnum` and subclass `State[I]`, `I` the app's tick inputs, for what it
   does: `enter`, `update` each tick (abstract), `exit`, and `progress` (0 to 1) when its default does not fit.
2. Declare its transitions in priority order: `after(seconds, target)`, `when(guard, target)`, `on(event, target)`;
   the events are the app's `IntEnum` too.
3. Build `Sequencer[I](states, initial, shared)` and call `update(timestamp, inputs)` on the app's tick.
4. Send `goto`, `submit_event` and `set_pause` from any thread; listen with `add_state_callback`.

A timed sequence of fixed lengths needs no states of its own: a `Playlist` builds them.

## The model

| Part             | What it is                                                                                       |
|------------------|--------------------------------------------------------------------------------------------------|
| `State[I]`       | entry, `update` each tick, exit, progress; `elapsed` and `prev` kept up to date by the sequencer |
| `after(seconds)` | a time event: fires once the state has run `seconds`, a number or a callable read when used      |
| `when(guard)`    | a change event: fires on the first tick `guard(inputs)` is true                                  |
| `on(event)`      | a signal event: fires when the event is submitted; an event no transition takes is dropped       |
| target           | a state id, `FINAL`, or a callable that picks one when it fires (UML's choice)                   |
| shared           | the transitions from any state                                                                   |
| `FINAL`          | UML's final state (`FinalState`): the machine is done, on its last state at progress 1           |
| `set_pause`      | a cue list's pause: time stops and the state's transitions wait                                  |
| `inputs`         | the app's own tick data, `I`, handed to the states and the guards as it is                       |

While paused, `update`, goto and the shared transitions still act. Once done, only a `goto` acts.

`progress` is by default elapsed over the state's first `after` time, and 0 for a state without one. `elapsed`
leaves paused time out.

## The tick

Each `update(timestamp, inputs)`:

1. the requests since the last tick, one at a time in the order they came (UML's run-to-completion): a goto
   switches, an event takes the first transition `on` it, the shared ones first
2. the shared transitions
3. the current state's `update`
4. its transitions, unless paused; on a switch the new state's `update` runs in the same tick
5. a frozen `SequencerState` (`state`, `state_progress`, `elapsed`, `done`) to the state callbacks

A switch exits the old state and enters the new one; a transition takes no time, so whatever takes time is a state.
The sequencer has no clock and no thread: time is the tick's `timestamp`, and the callbacks run on the tick's
thread.

## The playlist

`Playlist(states, order, seconds, loop)` plays the states in `order()`, each for `seconds(state)`, all read when
used, so a change in the panel counts from the next transition. Its states only wait their seconds: each goes to the
next, the last to `FINAL`, or with `loop()` back to the first. It starts done on the last state.

| Request  | What it does                                                        |
|----------|---------------------------------------------------------------------|
| `start`  | from done, to the first state; running, nothing                     |
| `next`   | to the next state, as if this one had run out                       |
| `stop`   | running, to the last state and done, as if the playlist had run out |

`progress(snapshot)` is the playlist's progress: the seconds of the states before this one plus its elapsed, over the
total, and 1 when done. A machine that branches or waits has no total, so the `Sequencer` has no overall progress.
