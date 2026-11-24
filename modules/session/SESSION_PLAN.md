# Session plan

Found by the utils scan of 2026-11-22 and the session scan of 2026-11-24. Each finding is **(seen)** in the code, or
**(deduction)**. Read on GitHub's deep-flow of 2026-11-24 (20dd751c).

The recording's chunk timer has moved to `modules/recording`, and `SequencerState` to `modules/sequencer`, the general
state machine ([SEQUENCER.md](../sequencer/SEQUENCER.md)); `modules/session` holds only this plan. The steps below move
hd_trio and white_space onto the sequencer; smile keeps its own (his word, 2026-11-24).

## B. The sequencer

B2. hd_trio adopts the `Playlist`, and `sequencer.py` goes. Its show stages become states (`ShowStage` →
   `ShowState`, the settings' `stages` → `states`, the show half of `render_stages.py`, HD_TRIO.md "The show"); the
   pose pipeline's `Stage` keeps its name. The panel's start, stop and skip call the playlist; its `/global/state`
   values and settings files' durations stay, `stages` → `states` in `studio.json` and `umu.json`. IDLE, the
   show's last cue, becomes OUTRO (his word; `/global/state` stays 11), a timed state like the others.
   inout's `OscSound` no longer sends `/global/progress`; a new hd_trio `OscSoundExtras` sends it from
   `playlist.progress`.
   The recording stops when OUTRO ends: hd_trio's state callback fires the session's stop on `done`, as the
   sequencer does today at the show's end **(seen**: `_advance_stage`**)**. That a component fires a settings field
   stays as today, an exception to the Settings rule; the intro recorder does the same **(seen)**. Where hd_trio
   behaved otherwise, it adapts: a stage of 0 seconds no longer waits for skip (no settings file has one **(seen)**).
   Checked by hd_trio's `test_sequencer.py`, rewritten, and live on his go: one full show on the simulator, before
   and after, on the screens and in Max (about 10 min).

B3. white_space adopts the `Sequencer`: each state's `needs_state_change` if-chain becomes its transition list,
   blackout the shared list, `manual.hold` and `manual.goto` call `pause` and `goto`, the motor command moves into
   `enter`. `StateMachine` keeps only its wiring (states, settings, tick). "Transition states" leaves `states.py`.
   It no longer sends `/global/progress`, which its Max patch does not read (his word); `docs/SOUND.md` follows.
   Checked by `test_state_machine.py` and `test_osc_sound_globals.py`.

## Rules this plan touches

- Naming: Name a concept after what it is in the domain, and use that one term everywhere it appears
- Settings: Settings connect the user and a component, not two components (B2's show end, kept as today)
- API evolution: Remove obsolete pathways instead of leaving parallel legacy ones
