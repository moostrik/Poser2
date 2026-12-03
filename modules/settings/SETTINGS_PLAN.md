# Settings plan

Topic A of `modules/settings/SETTINGS_PLAN.md`. The camera tab of deep_flow and low_flow, after its clean-up (18542c03 to 4a8d4ae6). Other apps only keep working; their tabs follow in their own refactor.

## A. The camera tab, second pass

- A1. **`advanced` only on live values** (`modules/camera`, `modules/recording`). The camera tab's clean-up marked startup (`INIT`) fields `advanced`: the connection fields (device_id, link, model_path, ethernet_resolution), the simulator's video_path and video_decoder, and the recorder's file fields (codec, quality, container, encoder, paths, keyframe_interval, fps). The tab row's `INIT` toggle already hides every startup value, so they are hidden twice. The mark leaves every `INIT` field; it stays on the live anti_banding, auto_iso_limit and exposure_region. Check: the settings, panel, camera and recording tests, pyright.

## Rules it touches

- CLAUDE.md Settings: "Settings connect the user and a component, not two components"
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones"
- `.claude/rules/panels.md`: "A panel holds the settings of its classes, a group each, in the order of its pipeline or execution"
