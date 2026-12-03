# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. Shared settings off READWRITE

A1. `Field.READWRITE` is deprecated (SETTINGS.md, Access), and deep_flow and low_flow log its warning for shared code:
the player's `in_out`, the LUT's `files` and `file`, the flow 3D monitor's `slice_position`, `yaw`, `pitch` and
`zoom`, the screen recorder's `size`, `portrait`, `width`, `height`, `in_out` and `play`, and the window manager's
`v_sync_window`. For each, trace who writes it: one only the user writes (a drag or the wheel in the monitor's
window included) becomes `WRITE`; one the code writes too becomes the user's `WRITE` setting and a `READ` field of the
value in use, declared right after it. The player and the screen recorder wait until the Settings thread is done
with their files.

## The rules it touches

- Settings connect the user and a component, not two components
- Remove obsolete pathways instead of leaving parallel legacy ones
- Prefer a description for every field and panel shown to the user
