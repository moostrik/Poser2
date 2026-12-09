# Apps plan

What is not built in `launcher.py`, `apps/__init__.py`, the apps' `main.py` and their renders: a main only starts,
wires and stops an app. The steps are proposals from the scan and the analysis of 2026-12-09 (deep-flow at 726525b66), with
Matthias's cards of that day: every stop goes through the window loop, and the launcher tears the app down when the
loop has returned. **(seen)** is read in the code, **(deduction)** is inferred.

## A. The launcher and the app's lifecycle

- **A1. An app is stopped three ways, and its contract is written nowhere.** Closing the window tears down on the
  main thread once the loop has ended (the window manager's exit callback); the panel's Exit and the timing session
  call `stop()` on their own thread while the loop still runs **(seen)**. For that each main guards `stop()` with
  `is_running` and reports `is_finished`, bare bools the launcher polls every 10 ms; a stop step that raises leaves
  `is_finished` unset and the launcher waits forever, in every app but smile **(seen)**; two stops at once can both
  pass the guard **(deduction)**. The launcher finds the class by a name ending in `Main`, gets a bare `type` and
  inspects the constructor for `args`, so pyright checks none of its uses **(seen)**. To do:
  - Every stop request goes through the window loop: the panel's `on_exit`, the timing session and the scripts call
    `render.stop()`, as Ctrl+C does. A hung window loop can then no longer be stopped from the panel (accepted, his
    card).
  - The launcher tears the app down (his card): it calls `start()` and `render.run()` and, in a `finally`, `stop()`:
    once, on the main thread, also when `start()` failed. The mains no longer register `stop()` as the loop's exit
    callback; the window manager has closed its windows and GLFW before it calls those, so the teardown meets the
    same state after `render.run()` **(seen)**, and the window manager stays as it is (`add_exit_callback` stays in
    its API, unused by the apps). `is_finished` and its poll go. `is_running` stays each main's own guard; the
    launcher no longer reads it.
  - An `App` Protocol in `apps/__init__.py` with what the launcher uses: the constructor (`simulation`, `interface`,
    `args`), `start()`, `stop()` and `render` (the window's `Render`: `run()`, `stop()`), read-only: as a plain
    member it would refuse a main whose render is its own class **(seen: run on a test file)**. `load_app` returns
    `type[App]`, so pyright checks the launcher's uses. The mains do not name it as a base: a Protocol base hands a
    main without `stop()` an empty one, and pyright's basic mode reports neither a missing method nor a wrong
    signature on a base **(seen: run on a test file)**. Each main says it is one in a line under its class,
    `_: type[App] = DeepFlowMain` (his card): there pyright reports a missing `stop()`, a wrong signature, a missing
    `render` and a constructor without the three arguments, at every commit **(seen: run on a test file, basic
    mode)**. Each main takes `args`, refusing any when it has none of its own; the launcher's look at the signature
    goes.
  - With it: the five mains, white_space's too; `scripts/depth_velocity_capture.py` and
    `scripts/white_space_probe.py`, which run an app and poll `is_finished`: their probe asks the loop to end, and
    the script stops the app when `render.run()` has returned.
- **A2. The launcher is one 95-line script body.** Everything from the process priority to the hard exit sits
  under `if __name__ == '__main__'`, with three nested functions, a second `from os import _exit` beside
  `os._exit`, `time.monotonic()` for the heartbeat, and a seven-line story around the GIL switch interval
  **(seen)**. To do: a `main()` of named functions (the arguments, `tune_process()`, the app's start, the heartbeat,
  the timing session, the window loop and the exit); `perf_counter`; the switch interval's comment keeps its measured
  limit (0.5 ms starved the pose callback queue) and what to watch, without the story.
- **A3. Two scripts start an app without the launcher's process settings.** `scripts/depth_velocity_capture.py` and
  `scripts/white_space_probe.py` copy the launcher's `DEPTHAI_LEVEL`, `OpenGL.ERROR_CHECKING` and logging lines but
  not its priority, its switch interval and its torch settings **(seen)**, so what `white_space_probe.py` times is
  not what the app runs at **(deduction)**. To do: both take the launcher's set-up (its import-time lines and
  `tune_process()`) in place of their copies. The torch settings stay the launcher's: they are the process's.
- **A4. The process ends by a hard exit.** The launcher and the two scripts end with `os._exit(0)`, which skips
  Python's own shutdown. It is there since the first commit (2025-02); its comment (2026-04) names GLFW, whose
  windows and library the window manager has closed by then **(seen: git log, `WindowManager._cleanup`)**. A hard
  exit hides a thread that a `stop()` did not end: a normal exit waits for every thread that is not a daemon, and
  the recorder's finish, the stream readers and smile's clip saver each have one **(seen)**; whether one outlives
  its `stop()` is not known **(deduction)**. To do (his card): after `stop()` the launcher logs every such thread
  still alive, by its name, and `main()` returns; the scripts end the same way. A thread that keeps the process
  alive is ended in its part's `stop()`. If what keeps it alive is third-party and cannot be ended on our side, the
  hard exit stays, with that reason as its comment. A `start()` that failed keeps its exit with code 1: of a
  half-started app `stop()` ends only what its guard lets it (`is_running` is set at the end of `start()`)
  **(seen)**.

## B. The apps' renders

- **B1. A render is handed its own children.** Each app's render takes `setup.render` and, beside it, that group's
  own `viewports`, `window` and (the flow apps) `screen_recording` **(seen, all five mains)**; a group that moves
  inside the render's settings has to be threaded through every main again, as `window` was. To do: each render
  reads its children from the group it is given; the five constructors lose those parameters. `flow`, a group
  beside `render`, stays one.
- **B2. The viewports' part of a flow app's render is written twice.** Of `DeepFlowRender`'s 35 methods, 22 are the
  same text in `LowFlowRender`, 181 lines **(seen: compared method by method)**. Fourteen are one job that is
  neither app's own, about 110 lines an app: following the viewports' stacks (`_follow_viewports`,
  `_monitor_layers`, `_allocate_monitor_layer`, `allocate_window_renders`), laying out the panels (`_make_layout`,
  `_read_panel_aspect_ratios`, `_update_layout`, `on_window_resize`) and drawing them (`_draw_panels`,
  `_draw_output`, `_draw_fit`, `_draw_border`, `_draw_screen_recording`, `_monitor_size`); a change to the
  viewports is made twice. To do: `ViewportsDraw` in `modules/render/shared`, named as rendering.md names a layer
  (what it draws, then its kind). It is given the `Viewports`, the window's settings and two things of the app's
  chain: a monitor's shape and a chain layer's allocation. It allocates and frees the monitors' layers as the
  stacks change, lays the panels out for the window's size, and draws the panels or the output alone. Each render
  keeps its chain, its `_make_monitor` and how a frame runs through its stages. `HdTrioRender` keeps its own: of the
  fourteen it holds three as the same text, the others differ or are absent (it draws per camera, a row per
  viewport, without a screen recording) **(seen)**. The chain itself (`ChainLayers`, `Size`, the tick's loop over
  the layers) stays as it is: the layer graph is parked on Matthias's word (2026-11-05). With it: RENDER.md's
  viewports section.

## C. hd_trio

- **C1. Main holds the perception pipeline.** `_make_perception`, `_models`, five relay methods
  (`_on_camera_tracklets`, `_on_pose_set`, `_on_crops`, `_on_masks`, `_on_recorded_masks`), six members that are
  `None` on one route, and `self.recorded` asked in six places with `assert`s to narrow **(seen)**: about 120 of
  main's 409 lines. low_flow holds the same choice as one `self.perception` behind a `PerceptionRoute` Protocol, one
  class a route **(seen)**. To do: hd_trio's own `PerceptionRoute` (`perception_route.py`), `PcPerception`
  (`pc_perception.py`, the models' route) and `RecordedPerception` (`recorded_perception.py`, the recording's
  tracklets, poses and masks); main makes the one `perception.source` names and wires it once. The unused `logging`
  and `logger` go with it. With it: HD_TRIO.md's paragraph on the source; the HD Trio thread, which works in this
  file, is told before the build.
- **C2. Main holds the session's OSC.** Main makes `OscReceiver(session.osc)`, binds three addresses and holds
  three `_on_osc_*` methods that only call the session or set its `name` **(seen)**; the settings are the
  session's own group. To do: `Session` takes the receiver and binds its own addresses; main starts and stops it.
  With it: `tests/test_session_recorders.py` and HD_TRIO.md's session paragraph.

## Checks

A start is `launcher.py -app <app> -sim -ni -timing 5 -warmup 5`: the app starts, writes its report and exits by
itself, in about half a minute; white_space and hd_trio in `.venv-oakd`.

| Step     | Check                                                                                               |
|----------|-----------------------------------------------------------------------------------------------------|
| A1       | A start of each of the five apps; deep_flow once more ended by Esc, by Ctrl+C and by the panel's Exit; each of the two scripts once, at its shortest |
| A2       | A start of deep_flow                                                                                |
| A3       | Each of the two scripts once, at its shortest                                                       |
| A4       | A start of each of the five apps and each of the two scripts once: the process ends by itself after its report, and the log names no thread left alive. deep_flow once more ended by Esc |
| B1       | pyright, each app's tests, a start of each of the five apps                                         |
| B2       | pyright, `modules/render/tests`, deep_flow's and low_flow's tests; a start of deep_flow and of low_flow. The panels and the output alone are Matthias's to look at in both apps |
| C1       | hd_trio's tests; a start of hd_trio with each `perception.source`, on a recording of `apps/hd_trio/data/recordings`: `PIPELINE` reports its models, `RECORDING` none, both show poses and masks on the monitors |
| C2       | hd_trio's tests; `/start/recording` and `/stop/recording` sent once to a running hd_trio            |

## The rules it touches

- Use a `Protocol` for what a consumer needs from a collaborator: A1, C1.
- Use `Lock` and `Event` for shared mutable state and lifecycle signals: A1 (the shared state goes).
- Read `time.perf_counter()` for every stamp and duration: A2.
- Reasons sit in the package's document, history in the commit: A2.
- A module is agnostic of the apps that use it: A3.
- Fix a problem where it is made, not where it shows: A4.
- Components take their settings object (or a `Group` of it) in the constructor: B1.
- `shared` holds the layers that are not general and that more than one app uses (rendering.md): B2.
- A layer's class is named after what it draws, then its kind (rendering.md): B2.
- `main.py` composes the app from reusable modules (app-lifecycle.md): C1, C2.
