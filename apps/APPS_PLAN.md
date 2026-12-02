# Apps plan

What is to be built across the apps' settings trees: the setup's tabs in the order of use, named after their package.

## A. The setup's tabs

1. **A4 The window goes into the render.** Problem, seen in code: `window` is a tab of its own at the setup's root in
   every app, while the render owns what it configures: each app's renderer subclasses `modules/window`'s `Render`,
   whose constructor makes the `WindowManager` from the group (`Render.__init__`, `modules/window/render.py`), and
   `main.py` hands the group straight to the render, as it does the recorder (`render.recorder`). The group is small
   (the loop's readouts, v-sync, the fps limit, each window's monitor, fullscreen and place) and is set together with
   the render's viewports, which sit in those windows. Fix: each app's `RenderSettings` gets
   `window: Group(<App>WindowManagerSettings)` as its last group (after `recorder` in deep_flow and low_flow);
   `SetupSettings` loses it; every use reads `settings.setup.render.window`.
   - Settings classes: `RenderSettings` in `apps/deep_flow/settings.py`, `apps/low_flow/settings.py`,
     `apps/hd_trio/settings.py`, `apps/white_space/settings.py` (`pinned=False` stays on the group) and
     `apps/smile/render/settings.py` (its `SmileWindowManagerSettings` is already declared above it; `apps/smile/settings.py`
     loses the group and its import). In the other four, `<App>WindowManagerSettings` is declared after `RenderSettings`
     and moves above it.
   - Call sites: `apps/deep_flow/main.py`, `apps/low_flow/main.py`, `apps/white_space/main.py`, `apps/hd_trio/main.py`
     (also its `bind`/`unbind` of `avg_fps`), `apps/smile/main.py` (also its loops over `window.windows` and the log line
     naming `window.window_1`). The renders take the group as before.
   - Settings files: `"window"` moves from `"setup"` into `"render"`, after its other keys, in
     `apps/deep_flow/data/settings/setup/settings.json`, `apps/low_flow/data/settings/setup/settings.json`,
     `apps/hd_trio/data/settings/setup/studio.json`, `umu.json`, `apps/smile/data/settings/setup/Smile.json`,
     `apps/white_space/data/settings/setup/public.json`, `studio.json`; nothing else in them changes.
   - Docs and docstrings: `modules/window/WINDOW.md` (an app's `render.window`, a card in the Render tab),
     `modules/window/render.py`, `window_manager.py`, `window_settings.py` (an app's `render.window` group),
     `apps/smile/SMILE.md` and `apps/smile/README.md` (`render.window.window_0` …).
   - Tests: every app's tests (hd_trio and white_space in `.venv-oakd`), `modules/window/tests`, the guard tests; the
     user checks the Render tab in each app. The window cards open in their default state once, as their path changes.

Rules it touches:
- `.claude/rules/panels.md`, a settings class mirrors the code it configures: A4 (the render makes the window manager)
- CLAUDE.md API evolution, settings files in sync and all call sites updated: A4
