# Session plan

Found by the utils scan of 2026-11-22 and the session scan of 2026-11-24; nothing here is built. Each finding is
**(seen)** in the code, or **(deduction)**. Read on GitHub's deep-flow of 2026-11-24 (20dd751c).

`modules/session` holds two unrelated things: `Session`, the recording's chunk timer, used by deep_flow, low_flow,
white_space, hd_trio and smile, and `SequencerState`, the snapshot the shows emit **(seen)**. The steps below move
each to its home, and the package goes.

## A. The chunk timer

A1. `Session` moves to `recording/chunk_timer.py`, renamed after what it is: `ChunkTimer` and `ChunkTimerSettings`
   ("chunk" is recording's noun: `ChunkInfo`, `make_chunk_name`). `ChunkTimerSettings` keeps start, stop, running,
   split and split_seconds; `output_path` and `name` go, since the timer never reads them and the recorders get them
   from the app's session group **(seen)**. The apps' groups keep the glossary's `session` / `control`. The five apps'
   mains, settings and tests import it from `recording` (smile: `main.py`, `cam/settings.py` **(seen)**). The
   hd_trio `PoseRecorder` (.h5) chain is not touched.
   Why: Packages "A package is one thing, and its name is that thing"; Naming "Name a concept after what it is".

A2. `ChunkTimer` gets a `stop()` that unbinds its start and stop; the five apps call it on teardown. It binds both and
   never unbinds them today **(seen)**.
   Its chunk wait moves from a plain `Event.wait` to a `utils.Waker`, and UTILS.md drops it from the timers on a
   plain wait.
   Why: Settings "Components that `bind()` must `unbind()` the same callbacks on teardown"; Time "A thread that waits
   for a moment waits on a `utils.Waker`" (the rule wins over UTILS.md).

A3. One `ChunkTimer` test in `recording/tests/`: start runs the timer, a short `split_seconds` fires `split`, stop
   ends it and unbinds. Today only deep_flow's and low_flow's `test_session.py` test it, the same app wiring test
   twice **(seen)**; those two stay, as tests of the apps' wiring.
   Why: Testing "unit-test infrastructure"; Packages "Its tests sit in its `tests/` folder".

## B. The sequencer

hd_trio's sequencer, white_space's state machine and smile's sequencer are each a finite state machine **(seen)**.
One general `Sequencer`, designed from the textbook and not from these apps, is the model future shows are built on
(deep_flow's included); hd_trio and white_space adapt to it, smile keeps its own (his word, 2026-11-24). Research of
2026-11-24 (show-control cue lists: QLab, Hog 4, WATCHOUT; Unity Animator, Unreal StateTree; Harel's statecharts;
Python's transitions, python-statemachine, Sismic): no library fits a caller's tick, and hierarchy adds no power over
a flat machine (Harel), so the core is flat **(deduction** from the sources**)**.

B1. `modules/sequencer`, the general model; `SequencerState` moves here and `modules/session` goes. The State pattern
   (Gamma et al., Nystrom) for a state's behavior, the UML state machine (Harel) for its transitions, the
   show-control cue list for a timed show. One term, "state", everywhere.
   - `State`, an ABC: `enter`, `update` each tick, `exit`, and `progress` (0 to 1; by default elapsed over its
     `after` time). Each takes the app's `inputs`, optional.
   - Transitions, an ordered list on each state, each `trigger → target`: `after(seconds)` (a time event; seconds
     is a callable, read when used), `when(guard)` (a change event, checked each tick), `on(event)` (a signal
     event, used once, dropped if unhandled). A shared list holds the transitions from any state. A transition to
     `FINAL`, UML's final state, ends the machine: it is done, and stays on its last state at progress 1. A
     transition takes no time.
   - `Sequencer(states, initial)`: `update(timestamp, inputs=None)` on the app's tick, with no clock or thread of
     its own. Each tick: the queue, the shared list, the state's `update`, then its transitions; on a switch,
     exit the old, enter the new, and the new one's `update` runs in the same tick. `submit_event(event)` and
     `goto(state)` (a cue list's go-to-cue) come from any thread into a queue, handled at the next tick one at a
     time (UML's run-to-completion). `pause` (a cue list's pause): time stops and transitions wait, `update` still
     runs; goto and the shared list still act. Each tick a frozen `SequencerState` (`state`, `state_progress`,
     `elapsed`, `done`) goes to a `utils.Broadcast`. No settings of its own.
   - `Playlist`, the cue list: built from the app's states, seconds and loop, read when used. Start goes to the
     first, each `after` to the next, the last's to `FINAL`, or with loop back to the first. Next skips; stop ends
     the show as if it had run out: on the last state, at progress 1, done. Stop when done does nothing; start
     begins again from done.
     `progress(state, elapsed)`: the seconds before this state plus its elapsed, over the total.
   - Tests in `modules/sequencer/tests/`: each trigger, the tick order, the queue at the next tick, pause, `FINAL`
     and done; the `Playlist`'s order, loop, next, stop and progress.
   - `modules/sequencer/SEQUENCER.md`: the model and how an app builds on it. glossary.md: the sequencer's state is
     `state`; not `stage`.
   Why: Packages "A package is one thing"; Types "an `ABC` for a family of classes that share code"; Concurrency "A
   callback list is a `utils.Broadcast`"; Time "take time from the frame or the tick"; Naming "one term everywhere";
   docs.md "A component is described in its own document"; API evolution "Remove obsolete pathways".

B2. hd_trio adopts the `Playlist`, and `sequencer.py` goes. Its show stages become states (`ShowStage` →
   `ShowState`, the settings' `stages` → `states`, the show half of `render_stages.py`, HD_TRIO.md "The show"); the
   pose pipeline's `Stage` keeps its name. The panel's start, stop and skip call the playlist; its `/global/state`
   values and settings files' durations stay, `stages` → `states` in `studio.json` and `umu.json`. IDLE, the
   show's last cue, becomes OUTRO (his word; `/global/state` stays 11), a timed state like the others.
   inout's `OscSound` drops `/global/progress`; a new hd_trio `OscSoundExtras` sends it from `playlist.progress`.
   The recording stops when OUTRO ends: hd_trio's state callback fires the session's stop on `done`, as the
   sequencer does today at the show's end **(seen**: `_advance_stage`**)**. That a component fires a settings field
   stays as today, an exception to the Settings rule; the intro recorder does the same **(seen)**. Where hd_trio
   behaved otherwise, it adapts: a stage of 0 seconds no longer waits for skip (no settings file has one **(seen)**).
   Checked by hd_trio's `test_sequencer.py`, rewritten, and live on his go: one full show on the simulator, before
   and after, on the screens and in Max (about 10 min).

B3. white_space adopts the `Sequencer`: each state's `needs_state_change` if-chain becomes its transition list,
   blackout the shared list, `manual.hold` and `manual.goto` call `pause` and `goto`, the motor command moves into
   `enter`. `StateMachine` keeps only its wiring (states, settings, tick). "Transition states" leaves `states.py`.
   It stops sending `/global/progress`, which its Max patch does not read (his word); `docs/SOUND.md` and inout's
   `INOUT.md` follow. Checked by `test_state_machine.py` and `test_osc_sound_globals.py`, with the renamed fields.

## Rules this plan touches

- Packages: A package is one thing, and its name is that thing
- Packages: Its tests sit in its `tests/` folder
- Naming: Name a concept after what it is in the domain, and use that one term everywhere it appears
- Settings: Components that `bind()` must `unbind()` the same callbacks on teardown
- Settings: Settings connect the user and a component, not two components (B2's show end, kept as today)
- Testing: unit-test infrastructure (settings, frame/features, serialization, utility primitives, geometry)
- API evolution: Remove obsolete pathways instead of leaving parallel legacy ones
- Concurrency: A callback list is a `utils.Broadcast`
- Time: Downstream of the camera, take time from the frame or the tick instead of reading a clock
- Types: Use a `Protocol` for what a consumer needs from a collaborator, an `ABC` for a family of classes that share code
- Time: A thread that waits for a moment waits on a `utils.Waker`
- docs.md: A component is described in its own document
