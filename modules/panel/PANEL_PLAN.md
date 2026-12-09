# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. The controls file

1. **One file of 38 classes.** `modules/panel/controls.py` is 1,589 lines and holds 38 classes; it is the panel's largest file and its most changed (87 commits), counted at 1b21cbe24. A package's files each hold one class or one subject. To do: a `controls/` folder with a file per family, the classes unchanged: the base (`Control` and its helpers), the switches and buttons, the sliders, the number and text fields, the selects, the colors, the lists, the group box and its parts, the builder (`control_class`, `build_control`, `build_entry`). The imports from `.controls` in the panel's own files and its test stay as they are. With it: the three places that name the file (PANEL.md, SETTINGS.md, the docstring of `modules/settings/widget.py`).

Checks: the panel's tests, pyright.

Rules:
- "Its files each hold one class or one subject, named after it": A1.
