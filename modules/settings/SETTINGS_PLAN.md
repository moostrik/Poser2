# Settings plan

Topic A of `modules/settings/SETTINGS_PLAN.md`. The camera tab of deep_flow and low_flow, after its clean-up (18542c03 to 4a8d4ae6). Other apps only keep working; their tabs follow in their own refactor.

## A. The camera tab, second pass

- A1. **Camera health holds its verdicts only** (`modules/camera`, every app with `CameraHealth`). `CameraHealthSettings` checks the slowest camera's rate three times: `avg_fps` shows the number, which each camera's readings already show; `camera` is the pinned light judged on it; `camera_fps` repeats the light's 5% test. `avg_fps` and `camera_fps` go; the group keeps the `camera` and `mount` lights, and `CameraHealth` still feeds the bar and the log. The apps' subclasses (`_CameraHealthSettings`) and any reader of the two fields change with it. Check: the camera tests, each app's tests, pyright.
- A2. **The IR lights come with depth** (`modules/camera/oak4`, deep_flow, low_flow, smile/cam). Every `Oak4CameraSettings` carries `ir_lights`, but the dot projector and the flood light light what the mono cameras see for stereo depth; low_flow and smile use the color camera only, so the group sets nothing there (low_flow's file holds flood light 1.0). `ir_lights` leaves `Oak4CameraSettings` and comes with the depth group in deep_flow's camera settings; the OAK4 camera drives the lights only when it has them. low_flow's and smile's files lose the key. Check: the oak4 tests, deep_flow, low_flow and smile tests, the file test before and after, pyright.
- A3. **`advanced` only on live values** (`modules/camera`, `modules/recording`). The camera tab's clean-up marked startup (`INIT`) fields `advanced`: the connection fields (device_id, link, model_path, ethernet_resolution), the simulator's video_path and video_decoder, and the recorder's file fields (codec, quality, container, encoder, paths, keyframe_interval, fps). The tab row's `INIT` toggle already hides every startup value, so they are hidden twice. The mark leaves every `INIT` field; it stays on the live anti_banding, auto_iso_limit and exposure_region. Check: the settings, panel, camera and recording tests, pyright.

## Rules it touches

- CLAUDE.md Settings: "Settings connect the user and a component, not two components"
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones"
- `.claude/rules/panels.md`: "A panel holds the settings of its classes, a group each, in the order of its pipeline or execution"
