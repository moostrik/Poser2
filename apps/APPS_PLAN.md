# Apps plan

What is not built in `launcher.py`, `apps/__init__.py`, the apps' `main.py` and their renders: a main only starts,
wires and stops an app. The steps are proposals from the scan and the analysis of 2026-12-09 (deep-flow at 726525b66), with
Matthias's cards of that day. **(seen)** is read in the code, **(deduction)** is inferred.

## A. hd_trio

- **A1. Main holds the session's OSC.** Main makes `OscReceiver(session.osc)`, binds three addresses and holds
  three `_on_osc_*` methods that only call the session or set its `name` **(seen)**; the settings are the
  session's own group. To do: `Session` takes the receiver and binds its own addresses; main starts and stops it.
  With it: `tests/test_session_recorders.py` and HD_TRIO.md's session paragraph.

## Checks

A start is `launcher.py -app <app> -sim -ni -timing 5 -warmup 5`: the app starts, writes its report and exits by
itself, in about half a minute; white_space and hd_trio in `.venv-oakd`.

| Step     | Check                                                                                               |
|----------|-----------------------------------------------------------------------------------------------------|
| A1       | hd_trio's tests; `/start/recording` and `/stop/recording` sent once to a running hd_trio            |

## The rules it touches

- `main.py` composes the app from reusable modules (app-lifecycle.md): A1.
