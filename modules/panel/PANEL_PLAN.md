# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. READWRITE goes

`Field.READWRITE` is deprecated (SETTINGS.md, Access); only hd_trio's fields still declare it (its plan, topic C).

A1. With no field left on it, `Access.READWRITE` goes: `Field.READWRITE`, the warning in `BaseSettings.initialize()`,
the panel's handling (`page.py` inputs, `controls.py` class) and their tests (`test_access`, `test_controls`), and its
paragraph in SETTINGS.md. It comes after hd_trio's topic C.

## The rules it touches

- Remove obsolete pathways instead of leaving parallel legacy ones: A1
- panel-look.md, "A small icon is a bare white Material icon" and "Status colors mark only a status": the action
  colors built in the panel want "An action's edge and text are green for a dialog's main action, red for one that
  stops or loses something, else white; an icon that stops or loses something is red, the file icon amber while
  unsaved" (on his word)
