# smile's plan

What is next for smile, the app in [SMILE.md](SMILE.md).

The new smile goes on location. The Mako, the lights and the sphere are on site; the site PC runs the old smile.
A new PC is installed as the root README's "New PC" says (`scripts\install.bat <app>`); smile's site folder, what git
does not bring, is on the scratch disk, `F:\_scratch\SMILE`.

## B. Install on site

- B1 No app runs. The old smile (not a Poser2 checkout) stays where it is, untouched, until C1 passes; its entry in
  the Startup folder is taken out. Git by hand if the PC has none; `git clone` of the branch into
  `C:\Developer\Poser2`, `git lfs pull`;
  `scripts\install.bat smile --startup` (the PC part, `.venv`, the face detector's engines for the site's GPU);
  `apps\smile\scripts\install.bat --from F:\_scratch\SMILE` (the scratch disk): ComfyUI, its models, the token and
  the photos in place, the smoke test passes; the log says `Face detector: … ready (TRT)`.

## C. Checks on site

- C1 The README's ON SITE CHECKS, each one; a check that passes gets its date there. Then the struck-through
  install steps in the root README and smile's README are deleted.

## D. Main's jobs

Proposals from the scan of the apps' mains of 2026-12-09, with Matthias's cards of that day: the visitor's run goes
to a class `Session`, which holds only that; each other job goes to its own part; the sound's class is `OscSound`.
Not for now (his word, 2026-12-09): the flow apps and hd_trio come first. **(seen)** is read in the code,
**(deduction)** is inferred.

`SmileMain` is the composition root and also does six jobs: `sequence_callback` (110 lines) steps the lights, the
sound's OSC, the laughter test, the scrolling name, the online turn and the visitor's run each frame, and its tests
run `SmileMain`'s methods on a stand-in for the app (`tests/test_main.py`, `test_main_osc.py`) **(seen)**. D1 to D5
give five jobs to their own parts, each wired to the sequencer's message in main, as hd_trio wires its sequencer's
state three times; D6 moves what is then left, the visitor's run, to `Session`. The sequencer's message goes to the
visitor's run first (main's `sequence_callback` until D6, `Session` from then) and to the parts after it: a frame's
order is the wiring's order, and the style is picked before the music id is sent **(seen)**. A part's entry point is
named by CLAUDE.md's data-flow rule. Each step moves its tests out of `test_main_osc.py` into the part's tests and
updates SMILE.md where it names `Main.sequence_callback`.

- **D1. The lights.** Main turns the message into a progress, full at `TIMEOUT`, and calls `lights.set_progress`
  **(seen)**. To do: `Lights` takes the sequencer's message itself; the `TIMEOUT` rule is its own.
- **D2. The sound's OSC.** Main holds the `OscSender`, queues `/music_id`, `/state`, `/progress` and the Audio
  tab's six controls every frame, and holds the laughter test's `_test_bang` **(seen)**. To do: `OscSound` in
  `apps/smile/audio/osc_sound.py`, smile's own class under the pose apps' name for their OSC to Max's sound (his
  card), holds the sender, takes the sequencer's message and queues them; the test's bang is its method.
- **D3. The laughter test.** Main calls `laughter_test.update(now)` from the sequence callback; it reads nothing of
  the sequence **(seen)**. To do: it is a render update callback, as the camera's and the face detector's `update`
  are. It then steps just before the sequencer in the same frame **(seen: the window manager calls the update
  callbacks, then the render's `update`)**.
- **D4. The scrolling name.** Main keeps `_face_seen`, set by the sequence's states and by `face_callback`, and
  works out whether the name waits, for `credit_scroller.update(now, blocked)` **(seen)**. To do: `CreditScroller`
  takes the sequencer's message and the face finder's frames itself and keeps the last face; the laughter test's
  switch, which blocks it too, it is given at construction.
- **D5. The online turn and its cell.** Main calls `online.update(now, message, ready, room_busy)` and
  `_online_cell()`, which works out the wall cell from the online settings and the turn and sets it on the clip
  player and the board **(seen)**. To do: `Online` takes the sequencer's message itself, is given the generator's
  readiness and the room's blocks at construction, as it is given its name and its music, and hands out its cell by
  a callback main wires to the board and the clip player. `Player` takes the cell (`set_online_cell`, as the board
  does) and works out its own index, which main computes today **(seen)**.
- **D6. The visitor's run.** What is left in main: whether a visitor may start (`sequencer.blocked`, the operator's
  status line and warm-up), the faces' judging (`_judging`, `_judge_image`, the face finder's reset,
  `face_callback`'s charge), the style pick, the capture, the generator's messages (`_show_generator_message`,
  `generator_callback`), the saving and the time limit (`_limit_visitor`), with the flags `_saving`, `_grin_saved`,
  `_style_picked`, `_judging`, `_visitor_start` and `_flash_time` **(seen)**. To do: they move to `Session` in
  `apps/smile/session.py`, given the parts it steps and the settings groups whose fields it reads (`generator`, and
  `render` and `audio` for the two switches that hold a visitor back). Main makes it and wires the sequencer's, the
  generator's, the face finder's and the uploader's callbacks to it, all in `__init__`: `start()` only starts.
  `args` loses its mutable default; `== True` and the import order are put right in passing.
  `tests/test_main.py` becomes the session's test.

The checks. A start is `launcher.py -app smile -sim -ni -timing 5 -warmup 5`: smile starts, writes its report and
exits by itself, in about half a minute.

- D1 to D5, each: the part's tests, `apps/smile/tests` and a start. An online turn is not run by the step (it needs
  the relay and a phone): it is taken once by hand after D5, as the README's SMILE ONLINE has it for a test on this
  PC, or on site with C1 when D is built before the install.
- D6: smile's tests; smile `-sim` on `20261121-194424_Oak Test_v2_v2` on iAAi with ComfyUI started
  (`start_comfy.bat`): one visitor from the face (or the panel's Sequence start) to the saved clip, then Esc.

## Open questions

## The rules it touches

- `.claude/rules/docs.md`, each fact in one place: C1 (the struck lines go)
- `.claude/rules/smile.md`, README.md current (on-site checks): C1
- CLAUDE.md, components take their settings object (or a `Group` of it) in the constructor: D6
- CLAUDE.md, name public data-flow methods by execution timing: D1, D2, D4, D5, D6
- `.claude/rules/app-lifecycle.md`, `main.py` composes the app from reusable modules: D1 to D6
- `.claude/rules/app-lifecycle.md`, start workers/services only after wiring is complete: D6
