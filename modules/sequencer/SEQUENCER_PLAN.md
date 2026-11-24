# Sequencer plan

Found by the package scan of 2026-11-24; nothing here is built. `goto` keeps its name (his word: not `submit_goto`). Each finding is **(seen)** in the code
or **(deduction)**.

## A. The model

A1. `State` generic over its app's inputs (`class State[I](ABC)`, `update(self, inputs: I)`), so a state's methods
   take the app's type as it is. Today every method takes `inputs: Any = None` (`state.py`, `State`), so
   white_space's states declare `StateContext | None` and assert it is there five times (`statemachine/states.py`:
   `StateBase.enter`, `StateBase.update`, `OffIdleState.progress`, `IntroIdleState.progress`, `EndState.enter`)
   **(seen)**.
   Why: Types "Fix a type error in this order: correct the annotation, narrow with `assert`…"; the annotation is the
   fault.

A2. Playlist's next event an `IntEnum` member, and SEQUENCER.md says an app's events are its `IntEnum`. Today it is
   the string `'next'` (`playlist.py`, `NEXT`) **(seen)**.
   Why: Types "Prefer `IntEnum` over string keys for dict lookups and identifiers".

A3. `Playlist.sequencer` private. It is public, while `Playlist` also wraps the same sequencer's `update` and state
   callbacks, so there are two ways in; no caller uses `.sequencer` (`apps/hd_trio/show_sequencer.py` uses the
   wrappers) **(seen)**.
   Why: Packages "Inside a package, code that does the same is written once".

A4. The final state a public sentinel type: `FINAL` is an instance of the private `_Final`, which `sequencer.py` and
   `playlist.py` import across files to type their targets (`state.py`, `_Final`, `Target`) **(seen)**.
   Why: Imports "Apps and modules import another package from its `__init__.py`"; within the package a private name
   crossing files is the same smell **(deduction)**.

## B. Tests and document

B1. Tests for the two drops: an event while paused that only the state's own list takes, and any event once done
   (`tests/test_sequencer.py` has neither) **(seen)**.
   Why: Testing "unit-test infrastructure".

B2. SEQUENCER.md: the table row `pause` names the method `set_pause` (`sequencer.py`, `Sequencer.set_pause`), and
   that row's cell breaks the table's column alignment **(seen)**.
   Why: docs.md "Align the columns in the source so the table reads in a plain-text editor"; "Refer to code by file and
   symbol".

## Rules this plan touches

- Types: Fix a type error in this order: correct the annotation, narrow with `assert` or `isinstance` where the code already guarantees the type, …
- Types: Prefer `IntEnum` over string keys for dict lookups and identifiers
- Packages: Inside a package, code that does the same is written once
- Testing: Rely on running the real-time system for integration; unit-test infrastructure
- docs.md: Align the columns in the source so the table reads in a plain-text editor
