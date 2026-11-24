# Session plan

Found by the utils scan of 2026-11-22 and the session scan of 2026-11-24. Each finding is **(seen)** in the code, or
**(deduction)**. Read on GitHub's deep-flow of 2026-11-24 (20dd751c).

The recording's chunk timer has moved to `modules/recording`, and `SequencerState` to `modules/sequencer`, the general
state machine ([SEQUENCER.md](../sequencer/SEQUENCER.md)); `modules/session` holds only this plan. hd_trio runs on
its `Playlist` (`show_sequencer.py`). The steps below are what is left; smile keeps its own sequencer (his word,
2026-11-24).

## B. The sequencer

B2. hd_trio's live check, on his go: one full show on the simulator, on the screens and in Max (`/global/state`,
   `/global/state/progress`, `/global/progress`), the recording stopping when OUTRO ends (about 10 min).

B3. white_space adopts the `Sequencer`: each state's `needs_state_change` if-chain becomes its transition list,
   blackout the shared list, `manual.hold` and `manual.goto` call `pause` and `goto`, the motor command moves into
   `enter`. `StateMachine` keeps only its wiring (states, settings, tick). "Transition states" leaves `states.py`.
   It no longer sends `/global/progress`, which its Max patch does not read (his word); `docs/SOUND.md` follows.
   Checked by `test_state_machine.py` and `test_osc_sound_globals.py`.

## Rules this plan touches

- Naming: Name a concept after what it is in the domain, and use that one term everywhere it appears
- API evolution: Remove obsolete pathways instead of leaving parallel legacy ones
