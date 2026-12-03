# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. The settings hints

1. **A1 A block carries no text.** Problem, seen in code: `block="X"` (from `row_label`) puts screen text into the settings, the interface detail the hints try to keep out; a box title names the group and each field's label names the field.
   - `block` becomes `block: bool` on a block's first field; every `block="X"` and `block=""` becomes `block=True`, in every app and module, the mirror, the panel and SETTINGS.md; the panel draws no block name. A field that reads unclear without it gets a better label from the settings thread.
   - Tests: settings and panel tests, a count that every block is kept; every app's `test_settings_files`, guard tests, pyright; he looks in the app.

## B. The widgets

1. **B1 One widget for a bool.** Problem, seen in code: a bool is a button filled when on (`Toggle`, the default, 174 fields) or a switch (`Switch`, 33 fields), by whether its author wrote `widget=Widget.switch`; both mean the same, and Quasar's on/off control is the switch (QToggle).
   - `Widget.toggle` and `Toggle` go; a bool resolves to `Widget.switch`; every `widget=Widget.switch` and hd_trio's `arm_record` lose their hint; SPANS, SETTINGS.md and PANEL.md follow.
   - Tests: settings and panel tests (the resolve, the spans), every app's `test_settings_files`, guard tests, pyright.
2. **B2 Every widget in one box, one row high, one look.** Problem, measured on a test page: the widgets are 7 heights (20, 21, 30, 40, 53, 60, 64 px) and a block lines them up at the bottom, so the tops are ragged; a slider, a radio, a switch, a point and a rect carry their name in a line of their own above, the select, number and input in their box. Seen in code: colors mean several things (a group's title in its hue, a toggle filled when on, a knob's arc), a list is ordered by small up and down arrows, a knob shows a range as a dial nobody drags precisely, and Quasar has no draggable number.
   - The box: every widget sits in Quasar's outlined dense field (QField, the widget in its `control` slot), its name inside at the left, its control at the right on the same line: a slider and a log slider Quasar's QSlider with the value at the right; a radio its segments; a switch its pill; a timeline its bar with in, out and the playhead; a color its chip and code; a point and a rect their x, y (w, h) side by side; a status light its lamp. Every widget gets it, those no field uses today too (radio, color_alpha, point2f, order, switch_list).
   - The heights: every box is 40 px; a list and a textarea take whole grid rows (n × 40 plus the 8 px gutters). In CSS, written once.
   - The widths: a point spans 3 columns, a rect 5, a list 4 and a layer list 6 at least; spans grow to fit as now.
   - A number is dragged per digit, as Blender's: a horizontal drag on a digit steps that digit's place, clamped to the field's min and max; a click types it; on a hover the cursor turns to a left-right arrow. It works by pointer events, a mouse and a touch alike, its digits with `touch-action: none`. It is our own control, used by the number, the slider's value, the point, the rect and the number list.
   - A ranged number shows a small upright bar at the right, beside its value, filled from the bottom to where the value sits in its range; the bar is not dragged. The knob goes: `Widget.knob`, `KnobControl`, `knob.py` and `knob.js`; every knob field becomes a number: hd_trio's `artnet_bars.py`, smile's `audio/settings.py`, white_space's projection layers (`playhead_marker.py`, `pose_instrument.py`) and synth (`envelope.py`, `oscillator.py`, `strobe.py`, the `KNOB` alias), and flow's `bridge_settings.py`, `lucas_kanade_flow_2d.py` and `lucas_kanade_flow_3d.py`.
   - A log slider's track is tapered, thin at the small end and wide at the large (a `clip-path` on Quasar's track).
   - A slider has no halo or glow while dragged (Quasar's focus ring turned off once in CSS).
   - A switch's whole box is its click target, its name included; its knob is white, its pill grey off and in the hue on.
   - A checkbox is a square: filled in the hue on, empty off; no check mark.
   - A radio's segments are white text with no outline; the chosen one is filled in the hue.
   - A button is a grey filled box, a step lighter than a field, with a lighter edge and its white word centered; it is in the hue only while pressed and keeps no state.
   - A status light is a flat lamp of about 20 px at the right of its box, in its verdict's color (green, amber, red, grey for unknown) with a glow, the box's edge in that color; dark when off.
   - A read-only value is dim text in a box with a dashed edge; an init field is dim in its normal box.
   - A group's title is white (#e6edf3) semibold; the group's hue sits only in its edge and tint; its fold arrow is a bare white icon, and a group that holds groups has its expand/collapse-all at the right of its title row.
   - A list has its grey name in a 40 px title row, a bare white fold arrow before it, and an item per 32 px row; its box is padded to whole grid rows. Folded, it is its title row alone. A list starts open; its fold state is kept as a group's is.
   - A reorderable list (playlist, order, layer list) is reordered only by dragging the drag handle at the right of a row, on a PC and a phone, by NiceGUI's `make_sortable` (the SortableJS NiceGUI ships, its `handle` option); the up and down arrows go. A dragged row's text and handle are in the hue, and an empty 32 px gap shows where it will land. A layer list's remove is a close icon in its row, its add an add icon at its end that opens the menu of the members not in the list; a remove asks no confirmation.
   - A viewport is a layer list: each layer a 32 px row with its fold arrow, its name, its remove and its drag handle; an opened layer with groups has its expand/collapse-all in its row. Opened, the layer shows its fields under its row, then its groups as group boxes in the viewport group's hue; no box repeats the layer's name, and the card's own hues by position go. A layer without settings is its row without the fold arrow.
   - Every small icon you touch (a select's arrow, a fold arrow, expand/collapse-all, a drag handle, remove, add) is a bare white Material icon (`arrow_drop_down`, `arrow_right`, `unfold_more`, `drag_handle`, `close`, `add`), one size, no box, written once; it is in the hue while pressed or dragged.
   - The colors, one meaning each: grey text is a name; white is what you change or grab (a value, a handle, a switch's knob, an icon); the hue is on, chosen or how much (a switch on, a slider's fill, the chosen segment, a checked box, the range bar, a timeline's clip) and whatever you hold while you hold it (a pressed button or icon, a slider's circle, a handle, a dragged row, a dragged digit); a grey filled box is a button; verdict colors are only in status lights; dim is what cannot be changed now.
   - The rules: these colors and actions go, one line each, into a new `.claude/rules/panel-look.md` with `paths: modules/panel/**`; the Rules thread gives feedback on the lines before they are written.
   - Docs: PANEL.md (the groups' hue, the grid's spans, the controls, the layer lists), SETTINGS.md (the knob goes, the number drags).
   - Tests: panel tests (the drag's step per digit, the clamp, the spans, the resolve without the knob); a Playwright test in `modules/panel/tests` starts a bare page and measures every widget at 40 px or whole rows; every app's `test_settings_files`, guard tests, pyright; he looks in the app, and checks the digit drag on a phone.

Rules it touches:
- New `.claude/rules/panel-look.md`: the panel's colors and actions, one line each.
