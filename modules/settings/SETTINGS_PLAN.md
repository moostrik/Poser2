# Settings plan

## A. Settings that are only settings, tab by tab

A group exists because the code has a part for it: a component, one of a repeated set, or a step of its component's work; never for a box, a fold or a place to hide values. Fields that set one thing together (one step, one quantity, a value and what controls it) form a `block`, in the order the code runs them. A rarely changed value is `advanced`. Every group has a one-line description. The tabs go one at a time, each shown to the user before it is written here; a module class used by several apps is decided once.

- A1. **The camera tab's values sit at their owner** (deep_flow, low_flow). The tab row holds `color`, `resolution` and `model_path`, used only by the one camera and shared down to `cam_0`, and `keyframe_interval`, used only by the recorder. Each moves to its owner and its share goes; `sim_enabled`, always set from `-sim`, gets `saved=False`. The settings files move the keys with their values. Check: the file test before and after, each app's tests, pyright.
- A2. **The camera tab reads coarse to fine** (deep_flow, low_flow; the module classes it holds change for every app). `camera_health` is the first group. Blocks: `cam_0` orientation (rotation, mirror, projection, view_tilt, tilt_correction, roll_offset), image (color, resolution, fps), connection (device_id, link, ethernet_resolution); `sensor` exposure (auto_exposure, exposure, iso), auto exposure (auto_exposure_lock, exposure_compensation, anti_banding, auto_iso_limit, exposure_region); `color_sensor` white balance (auto_balance, balance, auto_balance_lock), image (brightness, contrast, saturation, sharpness, denoise, chroma_denoise); `depth` confidence (confidence, edge), temporal (temporal_filter, temporal_alpha, temporal_delta), range (near, far); `simulator` playback (start, stop), recording (folder, refresh, held_tracks), in/out, chunks; `recorder` status first (enabled, name, start, stop, split_seconds, recording, join_queued), then the file (codec, quality, container, encoder, paths). Advanced: the connection block; anti_banding, auto_iso_limit, exposure_region; the simulator's video_path and video_decoder; the recorder's file block. A one-line description on every group of the tab. Check: the settings and panel tests, each app's tests, pyright, a 30 s `-sim` start of deep_flow (the tab reads as listed).

## Rules it touches

- CLAUDE.md Settings: "Settings connect the user and a component, not two components"
- CLAUDE.md Settings: "Prefer a description for every field and panel shown to the user"
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones"
- `.claude/rules/panels.md`: "A panel holds the settings of its classes, a group each, in the order of its pipeline or execution"
- `.claude/rules/panels.md`: "Within a group, prefer the fields in the order the code uses them"
