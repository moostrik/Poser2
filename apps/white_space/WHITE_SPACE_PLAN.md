# white_space's plan

What is next for white_space; what spans the apps is in the [refactor's plan](../../REFACTOR_PLAN.md).

## A. The recorder

With the app's refactor ([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)), tested with the refactored app; how the recorder
works is in [RECORDING.md](../../modules/recording/RECORDING.md):

- A1. A white_space recording of the new layout played by hand, beside the old ones, which play as they are.

## B. The session mode

- B1. The session mode goes: never used or needed (his word, 2026-11-24). `SessionModeSettings` and
  `statemachine.settings.session`, `StateContext.session`, the session transitions in `statemachine/states.py`
  (INTRO and PLAY on time, END without its wind-back), the session-mode text in `docs/STATES.md`, the `session` block
  in `public.json` and `studio.json`, and the session cases in `test_state_machine.py` **(seen)**.
  Checked by `test_state_machine.py`.

## C. Tracking

- C1. Shrink `seam.link_angle`, provisional at 15° with `link_height` 0.2 and `reacquire_angle` 7, until one
  player's two fields still overlap with their arms down at R 3.5 and two players a metre apart do not overlap at
  all; the body table in `docs/TRACKING.md`, *Seam settings*, says 8° should be enough. On the rig.

## Questions

- A plan view: `R` and the azimuth drawn on a floor plan, a way to read the installation now that the metres are
  calibrated?

- IDLE_INTRO is not meant to be a steady look (his word, 2026-11-24): today it returns IDLE's mix (`beam_playhead`
  1.0, `beam_blue_sound` 1.0) and differs only in sound **(seen**: `IdleIntroState` in `statemachine/states.py`,
  `docs/STATES.md` S3**)**. What it moves toward, over how long, and what it does when done and no one is hit yet?

## The rules it touches

- `CLAUDE.md` Testing, rely on running the real-time system for integration: A1
- `CLAUDE.md` API evolution, remove obsolete pathways instead of leaving parallel legacy ones: B1
- `CLAUDE.md` API evolution, keep settings files in sync with code changes: B1
