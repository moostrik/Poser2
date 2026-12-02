# Apps plan

What is to be built across the apps' settings trees: the setup's tabs in the order of use, named after their package.

## A. The setup's tabs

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
- CLAUDE.md Naming, qualify a name where two meet: A3 (`render.recorder` beside `camera.recorder`)
- CLAUDE.md API evolution, settings files in sync and all call sites updated: A3
