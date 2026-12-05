# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. READWRITE goes

`Field.READWRITE` is deprecated (SETTINGS.md, Access); only hd_trio's fields still declare it (its plan, topic C).

A1. With no field left on it, `Access.READWRITE` goes: `Field.READWRITE`, the warning in `BaseSettings.initialize()`,
the panel's handling (`page.py` inputs, `controls.py` class) and their tests (`test_access`, `test_controls`), and its
paragraph in SETTINGS.md. It comes after hd_trio's topic C.

## The rules it touches

- Remove obsolete pathways instead of leaving parallel legacy ones: A1
