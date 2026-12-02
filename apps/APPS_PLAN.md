# Apps plan

What is to be built across the apps' settings trees: the setup's tabs in the order of use, named after their package.

## A. The setup's tabs

1. **A1 Flow before render.** Problem, seen in code: in deep_flow and low_flow `SetupSettings` declares `render` before
   `flow`, so the Flow tab comes after Render, while the flow makes the picture that the render's viewports show (the
   order of use: camera, perception, pose, flow, render, window). The declaration order sets the tab order. Fix: swap
   the two lines in `apps/deep_flow/settings.py` and `apps/low_flow/settings.py`, and the setup docstrings' order. The
   settings files load in any order. Tests: `python -m unittest discover -s apps/deep_flow/tests -t .`, the same for
   low_flow.

2. **A2 `windows` becomes `window`.** Problem, seen in code: the group is named `windows` in every app, while a group
   that holds several of one thing is named after its package in the singular (`camera` holds `cam_0` …,
   `modules/camera`; this one is `modules/window`). Fix: `setup.windows` becomes `setup.window` in every app; the
   property `WindowManagerSettings.windows` (the list of its `window_N`) keeps its name, so `setup.window.windows`.
   - Code: the group in `apps/{deep_flow,low_flow,hd_trio,white_space,smile}/settings.py`; its uses in
     `apps/{deep_flow,low_flow,hd_trio,white_space,smile}/main.py`; `apps/smile/render/smile_render.py` takes it as
     `windows` (its attribute and parameter become `window`).
   - Settings files: the `"windows"` key becomes `"window"` in `apps/deep_flow/data/settings/setup/settings.json`,
     `apps/low_flow/data/settings/setup/settings.json`, `apps/hd_trio/data/settings/setup/studio.json`, `umu.json`,
     `apps/smile/data/settings/setup/Smile.json`, `apps/white_space/data/settings/setup/public.json`, `studio.json`.
   - Docs: `modules/window/WINDOW.md` (an app's `window` tab), `apps/smile/SMILE.md` and `apps/smile/README.md`
     (`windows.window_0` … become `window.window_0` …).
   - Each app's `WindowsSettings` is named after the class it configures, with the app's settings prefix:
     `DeepFlowWindowManagerSettings`, `LowFlowWindowManagerSettings`, `HdTrioWindowManagerSettings`,
     `WhiteSpaceWindowManagerSettings`, `SmileWindowManagerSettings`. Defined in each app's `settings.py` (smile's in
     `apps/smile/render/settings.py`, exported by `apps/smile/render/__init__.py`), used in `apps/smile/settings.py`
     and each app's render: `apps/deep_flow/render/deep_flow_render.py`, `apps/low_flow/render/low_flow_render.py`,
     `apps/hd_trio/render/hd_trio_render.py`, `apps/white_space/render/white_space_render.py`,
     `apps/smile/render/smile_render.py`.
   - Not this: `modules/board`'s `HasWindows` and the pose windows (`window_raw` …) are another thing.
   - Tests: every app's `tests/test_settings_files.py` (every file loads with no warning; hd_trio and white_space in
     `.venv-oakd`), `modules/window/tests`, the guard tests.

3. **A3 The screen recorder becomes `render.recorder`.** Problem, seen in code: `screen_recorder` is a tab of its own at
   the setup's root in deep_flow and low_flow, while it records the output, which the render draws and owns
   (`ScreenRecordingCompositor` holds the `ScreenRecorder`; `main.py` hands its settings to the render). A bare
   `recorder` tab would meet `camera.recorder` (the camera recordings, `modules/recording`); under the render the
   place qualifies it. Fix: `RenderSettings` gets `recorder: Group(ScreenRecorderSettings)`, last; `SetupSettings`
   loses `screen_recorder`; `main.py` passes `settings.setup.render.recorder`.
   - Code: `apps/deep_flow/settings.py`, `apps/low_flow/settings.py`, `apps/deep_flow/main.py`, `apps/low_flow/main.py`.
   - Settings files: `"screen_recorder"` moves into `"render"` as `"recorder"` in both apps'
     `data/settings/setup/settings.json`.
   - Docs: `modules/video/VIDEO.md` (the group is `render.recorder`, in the Render tab, not a tab at the root).
   - Tests: the deep_flow and low_flow tests, `modules/video/tests`, the guard tests.

Each step is one commit; the user checks the tabs in the app.

Rules it touches:
- `.claude/rules/panels.md`, an app's root may order its groups by use: A1
- CLAUDE.md Naming, one word everywhere, renamed in the same change: A2
- glossary.md, a settings class is named after the class it configures: A2 (`<App>WindowManagerSettings`)
- CLAUDE.md Naming, qualify a name where two meet: A3 (`render.recorder` beside `camera.recorder`)
- CLAUDE.md API evolution, settings files in sync and all call sites updated: A2, A3
