# The rules' plan

What is still to do on the rules in `CLAUDE.md` and `.claude/rules/`. A built step leaves this plan.

The plan follows the rules it works on. The plan rules hold for this file. Every line a step adds or changes is held against the Writing rules before it reaches Matthias, with the check in the same message.

Counts are from the rule files and the code at 726525b66: 1084 Python files in `modules/`, 366 in `apps/`. "The research" is the report of 2026-12-09 on how Claude uses rules.

## A. Each rule file against the Writing rules

A step is one message: what replaces what, and the check per line. A step that changes a "not" list changes `tests/test_glossary.py` with it, which keeps its own lists beside the glossary, `flow.md` and `smile.md`.

- A1. `pose-data.md` says three times that a frame is not changed, and two of its lines are in CLAUDE.md (NaN with score 0, copies). `pose-processing.md` has bullets of three and more rules, and two lines that are in CLAUDE.md (time from the frame, one failing item). Both use "should", "must" and "do not" where the Writing rules ask for "prefer" or a plain statement.
- A2. `tracking.md` opens with a line that tells to read two files before reasoning about identity, which describes no code. The gates it names (`same_cam_angle`, `reacquire_angle`) live in the panoramic tracker alone now, and the package's other tracker is OC-SORT: hold each line against the package as it is, as well as against the Writing rules. The first Identity bullet of `tracker-panoramic.md` holds four rules.
- A3. `rendering.md`, `gl.md` and `board.md` all load for the 117 files of `modules/render`. Of the 13 lines of `board.md` only the three on consumer typing are about code that reads a board. The last bullet of `rendering.md` holds three rules.
- A4. The first bullet of `flow.md` holds two rules: the fluid's textbook words, which repeat CLAUDE.md's "Name a concept by its textbook word" with the flow's words, and where boundary and body force are written. It waits until the units topic of `modules/flow/FLOW_PLAN.md` is built, which renames these inputs (Matthias, 2026-12-09).
- A5. About 30 CLAUDE.md bullets hold more than one rule. Go through them one at a time, with Matthias.

## B. Checks beside the prose

A rule in prose is followed most of the time, a check every time. Measured in the research: one simple rule, about two times in three.

- B1. A guard test fails only when someone runs it: the commit hook (`scripts/commit_rules.py`) lists the rules and runs pyright, not `tests/`. Measure how long `tests/` takes with `.venv`'s Python, the one the parity test needs; when it fits beside pyright in the hook's 150 s, the hook runs it and reports one line.
- B2. "Never change the White Space fixture firmware" has no exceptions and is held by prose only. A deny entry for the edit tools on `apps/white_space/data/firmware/**` in `.claude/settings.json` stops an edit in every session; a script can still write there. Built only on Matthias's word that names the settings file.
- B3. 33 `# type: ignore` comments (30 of them bare) stand in the tests of `pose`, `settings` and the panoramic strip, where the Types lines ask for the type to be fixed or for `# pyright: ignore[<rule>]`. The commit check does not see them, since pyright skips `tests/`; an editor reads them when the file is open (inferred). Bring each in line, in the order the Types lines give; checked by pyright run on those test files and by the three packages' tests.

## C. Textbook words

- C1. Scan CLAUDE.md, the rule files and the glossary for words that are not the textbook term, and propose the textbook one. Why: a word of our own needs a definition; a textbook word has one (Matthias, 2026-11-25). For later.

## Rules it touches

- `pose-data.md`, `pose-processing.md`: A1
- `tracking.md`, `tracker-panoramic.md`: A2
- `rendering.md`, `gl.md`, `board.md`: A3
- `flow.md`: A4
- CLAUDE.md "One rule per bullet": A5
- `white-space.md`: B2, its text unchanged
- CLAUDE.md "Types": B3, its text unchanged
- The glossary: C
