# The rules' plan

What is still to do on the rules in `CLAUDE.md` and `.claude/rules/`. A built step leaves this plan.

The plan follows the rules it works on. The plan rules hold for this file. Every line a step adds or changes is held against the Writing rules before it reaches Matthias, with the check in the same message.

Counts are from the rule files and the code at 726525b66: 1084 Python files in `modules/`, 366 in `apps/`. "The research" is the report of 2026-12-09 on how Claude uses rules.

## A. The rules about rules and plans

- A1. Two Writing rules do not meet the Writing rules. "No incident history, no examples unless the rule is ambiguous without one" holds two rules, and its incident half is already said by the general line and the reason line: it becomes "Add an example only when the rule is ambiguous without one". "A rule describes the codebase as it should look" is worded without exceptions and has 36 (the Writing rules and the lines on running code, plans and threads, which stay): it becomes "Prefer a rule that describes the codebase as it should look".
- A2. "Never delete or rewrite a plan without confirmation; propose the change first" asks a yes for plan text, where only a change in code needs a go (Matthias, 2026-12-07); sessions on the PC ask for that yes (inferred). `plans.md` already keeps an empty plan and a worked-out change. What only this line says is that a thread discusses its own new ideas before it writes them into a plan. To decide with Matthias: the line goes, or a line keeps that part.

## B. Each rule file against the Writing rules

A step is one message: what replaces what, and the check per line. A step that changes a "not" list changes `tests/test_glossary.py` with it, which keeps its own lists beside the glossary, `flow.md` and `smile.md`.

- B1. `app-lifecycle.md` loads for all 366 Python files in `apps/`. Of its 12 lines, four cannot be checked ("early", "cleanly", "deterministic order", "ambiguous") and two are in CLAUDE.md already (settings as data, components built from their settings). `apps/APPS_PLAN.md` rests steps on three of its lines; its closing list follows what changes.
- B2. `pose-data.md` says three times that a frame is not changed, and two of its lines are in CLAUDE.md (NaN with score 0, copies). `pose-processing.md` has bullets of three and more rules, and two lines that are in CLAUDE.md (time from the frame, one failing item). Both use "should", "must" and "do not" where the Writing rules ask for "prefer" or a plain statement.
- B3. `tracking.md` opens with a line that tells to read two files before reasoning about identity, which describes no code. The gates it names (`same_cam_angle`, `reacquire_angle`) live in the panoramic tracker alone now, and the package's other tracker is OC-SORT: hold each line against the package as it is, as well as against the Writing rules. The first Identity bullet of `tracker-panoramic.md` holds four rules.
- B4. `rendering.md`, `gl.md` and `board.md` all load for the 117 files of `modules/render`. Of the 13 lines of `board.md` only the three on consumer typing are about code that reads a board. The last bullet of `rendering.md` holds three rules.
- B5. Small edits, in one message:
  - "Use threads with explicit synchronization, not async/await" is worded without exceptions and has two: smile's relay and the panel's page (`modules/panel/page.py`, `dialog.py`).
  - The thread-loop line of `smile.md` repeats CLAUDE.md's.
  - Four lines ask what the code does nearly everywhere and a model does unasked: PEP 8 (not counted), modern typing (no old `typing` name in any file), return type hints (26 of 4079 public functions lack one), the logger line (237 times, 3 loggers with another name). One small test in the research found that such lines change nothing (inferred for ours); they are candidates to go.
  - `camera.md` and `flow.md` each have one bullet of three and more rules: the two venvs, and the fluid's textbook words.
  - `panel-look.md` has two lines that never had the check: the eye and the remove in a row, and a layer list's height.
  - The glossary holds names that more than one package uses; the sequencer's state on the board (`HasSequencerState`) is used by hd_trio alone.
- B6. About 30 CLAUDE.md bullets hold more than one rule. Go through them one at a time, with Matthias.

## C. Checks beside the prose

A rule in prose is followed most of the time, a check every time. Measured in the research: one simple rule, about two times in three.

- C1. A guard test fails only when someone runs it: the commit hook (`scripts/commit_rules.py`) lists the rules and runs pyright, not `tests/`. Measure how long `tests/` takes with `.venv`'s Python, the one the parity test needs; when it fits beside pyright in the hook's 150 s, the hook runs it and reports one line.
- C2. "Never change the White Space fixture firmware" has no exceptions and is held by prose only. A deny entry for the edit tools on `apps/white_space/data/firmware/**` in `.claude/settings.json` stops an edit in every session; a script can still write there. Built only on Matthias's word that names the settings file.
- C3. 33 `# type: ignore` comments (30 of them bare) stand in the tests of `pose`, `settings` and the panoramic strip, where the Types lines ask for the type to be fixed or for `# pyright: ignore[<rule>]`. The commit check does not see them, since pyright skips `tests/`; an editor reads them when the file is open (inferred). Bring each in line, in the order the Types lines give; checked by pyright run on those test files and by the three packages' tests.

## D. Textbook words

- D1. Scan CLAUDE.md, the rule files and the glossary for words that are not the textbook term, and propose the textbook one. Why: a word of our own needs a definition; a textbook word has one (Matthias, 2026-11-25). For later.

## Rules it touches

- CLAUDE.md "Writing rules": A1
- CLAUDE.md "Plans and commits": A2
- `app-lifecycle.md`: B1
- `pose-data.md`, `pose-processing.md`: B2
- `tracking.md`, `tracker-panoramic.md`: B3
- `rendering.md`, `gl.md`, `board.md`: B4
- CLAUDE.md "Project shape", "Concurrency", "Types", "Error handling"; `smile.md`, `camera.md`, `flow.md`, `panel-look.md`, the glossary: B5
- CLAUDE.md "One rule per bullet": B6
- `white-space.md`: C2, its text unchanged
- CLAUDE.md "Types": C3, its text unchanged
- The glossary: D
