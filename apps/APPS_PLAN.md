# Apps plan

What is not built in `launcher.py`, `apps/__init__.py`, the apps' `main.py` and their renders: a main only starts,
wires and stops an app. The steps are proposals from the scan and the analysis of 2026-12-09 (deep-flow at 726525b66), with
Matthias's cards of that day. **(seen)** is read in the code, **(deduction)** is inferred.

## A. hd_trio

- **A1. Main holds the perception pipeline.** `_make_perception`, `_models`, five relay methods
  (`_on_camera_tracklets`, `_on_pose_set`, `_on_crops`, `_on_masks`, `_on_recorded_masks`), six members that are
  `None` on one route, and `self.recorded` asked in six places with `assert`s to narrow **(seen)**: about 120 of
  main's 409 lines. low_flow holds the same choice as one `self.perception` behind a `PerceptionRoute` Protocol, one
  class a route **(seen)**. To do: hd_trio's own `PerceptionRoute` (`perception_route.py`), `PcPerception`
  (`pc_perception.py`, the models' route) and `RecordedPerception` (`recorded_perception.py`, the recording's
  tracklets, poses and masks); main makes the one `perception.source` names and wires it once. The unused `logging`
  and `logger` go with it. With it: HD_TRIO.md's paragraph on the source; the HD Trio thread, which works in this
  file, is told before the build.
- **A2. Main holds the session's OSC.** Main makes `OscReceiver(session.osc)`, binds three addresses and holds
  three `_on_osc_*` methods that only call the session or set its `name` **(seen)**; the settings are the
  session's own group. To do: `Session` takes the receiver and binds its own addresses; main starts and stops it.
  With it: `tests/test_session_recorders.py` and HD_TRIO.md's session paragraph.

## Checks

A start is `launcher.py -app <app> -sim -ni -timing 5 -warmup 5`: the app starts, writes its report and exits by
itself, in about half a minute; white_space and hd_trio in `.venv-oakd`.

| Step     | Check                                                                                               |
|----------|-----------------------------------------------------------------------------------------------------|
| A1       | hd_trio's tests; a start of hd_trio with each `perception.source`, on a recording of `apps/hd_trio/data/recordings`: `PIPELINE` reports its models, `RECORDING` none, both show poses and masks on the monitors |
| A2       | hd_trio's tests; `/start/recording` and `/stop/recording` sent once to a running hd_trio            |

## The rules it touches

- Use a `Protocol` for what a consumer needs from a collaborator: A1.
- `main.py` composes the app from reusable modules (app-lifecycle.md): A1, A2.
