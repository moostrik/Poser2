# Session plan

Found by the utils scan of 2026-11-22 and the session scan of 2026-11-24. Each finding is **(seen)** in the code, or
**(deduction)**. Read on GitHub's deep-flow of 2026-11-24 (20dd751c).

The recording's chunk timer has moved to `modules/recording`, and `SequencerState` to `modules/sequencer`, the general
state machine ([SEQUENCER.md](../sequencer/SEQUENCER.md)); `modules/session` holds only this plan. hd_trio runs on
its `Playlist` (`show_sequencer.py`), white_space on its `Sequencer` (`statemachine/`); smile keeps its own sequencer
(his word, 2026-11-24). What is left is a live check.

## B. The sequencer

B2. hd_trio's live check, on his go: one full show on the simulator, on the screens and in Max (`/global/state`,
   `/global/state/progress`, `/global/progress`), the recording stopping when OUTRO ends (about 10 min).

## Rules this plan touches

- Testing: Rely on running the real-time system for integration
