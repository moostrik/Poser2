# Panel plan

Proposed steps from the package scan of 2026-11-24 (deep-flow at b61cfd5e). **(seen)** is read in the code or
measured, **(deduction)** inferred.

How a value the app writes reaches the screen today: the app's link thread diffs the whole tree every
`LINK_INTERVAL` (100 ms, `server.py`) and sends the changes; the panel process sets them on its mirror; each
client's `ui.timer` (`POLL_INTERVAL`, 250 ms, `poll.py`) then polls every control. Two clocks in a row: a readout
shows up to 350 ms late, 175 ms on average **(deduction, from the two intervals)**.

## A. The always-updating fields

- A1. Show a mirror value the moment it is set: each control that can change binds its field (and its `options`
  field) on the mirror and shows the value in the callback; `poll.py`, the page's timer and `POLL_INTERVAL` go.
  The callback compares with `shown`, which stays the echo guard; `Control.commit` sets `shown` before it writes,
  so a control's own commit is not shown twice. `show()` only sets values on elements that exist and never builds
  one: another client's commit runs its callback inside that client's slot. A client's controls unbind on NiceGUI's
  `client.on_delete`. With it: `Control.polled` / `polls()` become a name for "can change" (`bound` / `binds()`),
  `build_page`'s count and its log line in `process.py` ("%d polled controls") and the comment there on "every
  other client's poll" follow. `LINK_INTERVAL` stays 100 ms (his choice, 2026-11-24). Why: `poll.py`'s reason ("a
  bind per write would flood the websocket and call NiceGUI from the GL thread") held when the panel ran in the
  app; the mirror now lives in the panel process and is written only on NiceGUI's loop, by `AppLink._apply` (one
  batch per link tick) and by the controls' commits, which NiceGUI calls on its loop (`events.handle_event`)
  **(seen)**. A readout then shows at most 100 ms late, one clock instead of two, and the page's work follows the
  values that changed, not every control of every client four times a second **(deduction)**. Check: the panel
  tests; `test_poll.py` replaced by a test of the bind and the unbind with two clients open, one closed partway
  through (which also shows `on_delete` fires for a closed client, **deduction** until then); `test_controls.py`'s
  poll and echo tests moved to the callback.
- A2. Fill the log drawer only while it is open, keep it to the log buffer's length, and give it its own interval
  (`LOG_INTERVAL`, 250 ms as now, in `log_drawer.py`) in place of `POLL_INTERVAL`, which A1 removes. Why:
  `_poll_log` adds a label per new line while the drawer is hidden too, and nothing removes them until it is
  opened, so on an install that runs for days a client's page grows without bound **(seen, `log_drawer.py`)**;
  `_full_refresh` does not move the cursor, so lines that arrive between the last poll and an open show twice
  **(seen)**; `page.build_page` passes it `POLL_INTERVAL` **(seen)**.

## B. The panel's cost to the app

- B1. Measure how long the link's tick holds the GIL in one go: `ValueDiff.changes()` and the sends, each tick's
  duration as p50, p95 and max, with the readouts changing, deep_flow `-sim` on `20261112-125832_measure`, 30 s
  after a 10 s warm-up, timed with a probe that is not committed; the numbers go to `PANEL.md` (C1). Why: the link thread is the panel's only work in the
  app's process, a Python loop over every field of the tree, and a long hold delays the other Python threads'
  callbacks by that much; in the cloud a tick takes 0.18 ms for deep_flow's 715 fields with nothing changing
  **(seen, cloud container, settings tree on its defaults)**, which says no fix is needed, but not on the PC with
  values changing **(deduction)**.

## C. Document and names

- C1. Write `PANEL.md`: the two processes and the link (pointing to `server.py`'s docstring for the messages), the
  path of a value and its latency, B1's table, the controls' design principles now in `controls.py`'s module
  docstring, and the Edge window's reasons now in `app_window.py`'s comments. `SETTINGS.md` links to it where it
  describes the panel; its Access table's "Polled" column and the line under it ("The panel polls every field but
  an `INIT` one") follow A1. Why: the package has no document, and CLAUDE.md "A docstring says what the thing is;
  reasons sit in the package's document" **(seen)**.
- C2. Names: "centred" to "centered" (`static/panel.js`), "field/config name" to "field or group name"
  (`controls.generate_label`, which labels both). Why: glossary, American spelling **(seen)**.

## Rules it touches

- Concurrency: "A part that only needs the latest value, like the render, reads it at its own tick" (the link
  keeps reading the app at its tick; A1 changes only the panel process)
- Settings: "Components that `bind()` must `unbind()` the same callbacks on teardown" (A1)
- Docstrings: "Reasons sit in the package's document, history in the commit" (C1)
- Glossary: American spelling (C2)
