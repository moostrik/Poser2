# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. READWRITE goes

`Field.READWRITE` is deprecated (SETTINGS.md, Access); only hd_trio's fields still declare it (its plan, topic C).

A1. With no field left on it, `Access.READWRITE` goes: `Field.READWRITE`, the warning in `BaseSettings.initialize()`,
the panel's handling (`page.py` inputs, `controls.py` class) and their tests (`test_access`, `test_controls`), and its
paragraph in SETTINGS.md. It comes after hd_trio's topic C.

## B. A linked field

B1. Both ends of a share show a link icon. Today `controls._wiring_css_class` gives a field shared from another
`poser-synced`, an amber left edge, and the field that owns a share `poser-source`, a blue one (panel.css), so amber
says something other than a status or an action. Both ends of a share show a small white `link` icon after the
field's name, from the header's set (Material Icons Outlined, `o_link`); both classes and their CSS go; the tooltip
keeps naming the owner or the targets (`wiring_label`).

## Checks

| Step | Check |
|------|-------|
| B1   | the panel's tests, pyright; Matthias opens the panel |

## The rules it touches

- Remove obsolete pathways instead of leaving parallel legacy ones: A1, B1
- panel-look.md, "Green, amber and red mark a status or an action, nothing else": B1
