# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. Shared settings off READWRITE

A1. `Field.READWRITE` is deprecated (SETTINGS.md, Access), and every app logs its warning for the player's `in_out`
(`modules/recording/player/player.py`). Trace who writes it: if only the user, it becomes `WRITE`; if the code too, the
user's `WRITE` setting and a `READ` field of the value in use, declared right after it. Waits until the Settings thread
is done with the recording files.

## The rules it touches

- Settings connect the user and a component, not two components
- Remove obsolete pathways instead of leaving parallel legacy ones
- Prefer a description for every field and panel shown to the user
